import json
import time

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

from .common import IGNORE, PAD_ID, set_seed, text_to_chars_labels
from .metrics import from_counts
from .vocab import Vocab


class GRUTagger(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden, layers, bidirectional, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hidden, num_layers=layers, batch_first=True,
                          bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        self.fc = nn.Linear(hidden * (2 if bidirectional else 1), 2)

    def forward(self, ids, lengths):
        x = self.drop(self.emb(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        return self.fc(self.drop(out))  # (B, L, 2)


class SpacingDataset(Dataset):
    def __init__(self, texts, vocab):
        self.items = []
        for t in texts:
            chars, labels = text_to_chars_labels(t)
            # 문장 마지막 글자는 항상 0 이므로 손실에서 제외(IGNORE)
            self.items.append((vocab.encode(chars), labels[:-1] + [IGNORE]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    lengths = torch.tensor([len(x) for x, _ in batch], dtype=torch.long)
    L = int(lengths.max())
    ids = torch.full((len(batch), L), PAD_ID, dtype=torch.long)
    labels = torch.full((len(batch), L), IGNORE, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        labels[i, :len(y)] = torch.tensor(y)
    return ids, labels, lengths


def _run_epoch(model, loader, device, loss_fn, opt=None, grad_clip=None):
    train = opt is not None
    model.train(train)
    tp = fp = fn = tn = 0
    total_loss, total_n = 0.0, 0
    with torch.set_grad_enabled(train):
        for ids, y, lengths in loader:
            ids, y = ids.to(device), y.to(device)
            mask = y != IGNORE
            n = int(mask.sum())
            if n == 0:
                continue
            logits = model(ids, lengths)
            loss = loss_fn(logits.reshape(-1, 2), y.reshape(-1))
            if train:
                opt.zero_grad()
                loss.backward()
                if grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
            total_loss += loss.item() * n
            total_n += n
            pred = logits.argmax(-1)
            tp += int(((pred == 1) & (y == 1) & mask).sum())
            fp += int(((pred == 1) & (y == 0) & mask).sum())
            fn += int(((pred == 0) & (y == 1) & mask).sum())
            tn += int(((pred == 0) & (y == 0) & mask).sum())
    m = from_counts(tp, fp, fn, tn)
    m["loss"] = total_loss / max(total_n, 1)
    return m


def train_neural(name, cfg, paths, vocab, train_texts, valid_texts):
    mcfg, tcfg = cfg["models"][name], cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    tr = DataLoader(SpacingDataset(train_texts, vocab), batch_size=tcfg["batch_size"],
                    shuffle=True, collate_fn=collate, generator=g)
    va = DataLoader(SpacingDataset(valid_texts, vocab), batch_size=tcfg["batch_size"],
                    shuffle=False, collate_fn=collate)

    model = GRUTagger(len(vocab), **mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)
    print(f"[{name}] device={device} params={n_params:,} cfg={mcfg}")

    best, bad, history = -1.0, 0, []
    ckpt = paths["ckpt_dir"] / f"{name}.pt"
    for ep in range(1, tcfg["epochs"] + 1):
        t0 = time.time()
        tm = _run_epoch(model, tr, device, loss_fn, opt, tcfg.get("grad_clip"))
        vm = _run_epoch(model, va, device, loss_fn)
        history.append({"epoch": ep, "train_loss": tm["loss"], "train_macro_f1": tm["macro_f1"],
                        "valid_loss": vm["loss"], "valid_macro_f1": vm["macro_f1"],
                        "valid_accuracy": vm["accuracy"], "sec": round(time.time() - t0, 1)})
        print(f"  ep{ep:02d} train_loss={tm['loss']:.4f} valid_loss={vm['loss']:.4f} "
              f"valid_macroF1={vm['macro_f1']:.4f} acc={vm['accuracy']:.4f} ({history[-1]['sec']}s)")
        if vm["macro_f1"] > best:  # 모델 선택은 valid 로만
            best, bad = vm["macro_f1"], 0
            torch.save({"state_dict": model.state_dict(), "model_cfg": mcfg,
                        "vocab_size": len(vocab), "epoch": ep, "valid_macro_f1": best}, ckpt)
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                print(f"  early stop (patience={tcfg['patience']})")
                break
    (paths["results_dir"] / f"history_{name}.json").write_text(
        json.dumps({"params": n_params, "model_cfg": mcfg, "best_valid_macro_f1": best,
                    "history": history}, indent=2), encoding="utf-8")
    print(f"[{name}] best valid macro-F1 = {best:.4f} → {ckpt}")


class NeuralPredictor:
    def __init__(self, model, vocab, device):
        self.model, self.vocab, self.device = model.eval(), vocab, device

    @classmethod
    def load(cls, ckpt_path, vocab_path):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = GRUTagger(ck["vocab_size"], **ck["model_cfg"]).to(device)
        model.load_state_dict(ck["state_dict"])
        return cls(model, Vocab.load(vocab_path), device)

    @torch.no_grad()
    def predict_chars(self, seqs, batch_size=256):
        out = [None] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))  # 길이순 → 패딩 최소화
        for s in range(0, len(order), batch_size):
            idx = [i for i in order[s:s + batch_size] if seqs[i]]
            for i in order[s:s + batch_size]:
                if not seqs[i]:
                    out[i] = []
            if not idx:
                continue
            ids, _, lengths = collate([(self.vocab.encode(seqs[i]), [IGNORE] * len(seqs[i])) for i in idx])
            pred = self.model(ids.to(self.device), lengths).argmax(-1).cpu().tolist()
            for k, i in enumerate(idx):
                p = pred[k][:len(seqs[i])]
                p[-1] = 0  # 마지막 글자 뒤는 항상 붙임
                out[i] = p
        return out
