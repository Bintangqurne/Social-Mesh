FT_DIR = Path(DATA_DIR) / 'finetune'
FT = dict(max_length=128, batch_size=16, epochs=3, lr=5e-5, train_top_layers=4, per_account=30, warmup=0.1, weight_decay=0.01)
# Hanya IndoBERTweet (embedding Transformer terbaik menurut CV di 7.6): satu kali pelatihan ±26 menit di GTX 1650, 6 kali untuk
# 5 fold + data latih penuh. IndoBERT bisa ditambahkan di sini dengan nama 'IndoBERT fine-tuned'.
FT_MODELS = {
    'IndoBERTweet fine-tuned': ('indolem/indobertweet-base-uncased', text_for_indobertweet),
}
texts_by_account = messages.groupby('authorKey')['text'].apply(list)


def finetune_and_score(model_id, prepare, train_keys, train_labels, score_keys, seed=SEED):
    # Melatih BERT pada pesan akun latih (label akun diturunkan ke setiap pesannya), lalu skor akun = rata-rata peluang buzzer
    # semua pesannya. Hanya `train_top_layers` lapisan teratas + classifier yang dilatih (GPU 4 GB).
    import os
    os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
    warnings.filterwarnings('ignore', module='tqdm')
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2).to(device)
    n_layers = model.config.num_hidden_layers
    for name, parameter in model.named_parameters():
        trainable = name.startswith(('classifier', 'bert.pooler')) or any(
            name.startswith(f'bert.encoder.layer.{i}.') for i in range(n_layers - FT['train_top_layers'], n_layers))
        parameter.requires_grad = trainable

    texts, labels = [], []
    for key, label in zip(train_keys, train_labels):
        own = texts_by_account[key]
        if len(own) > FT['per_account']:   # batasi pesan per akun supaya akun yang sangat aktif tidak mendominasi
            own = [own[i] for i in sorted(rng.choice(len(own), FT['per_account'], replace=False))]
        texts += [prepare(t) for t in own]
        labels += [int(label)] * len(own)
    labels = np.array(labels)
    weight = torch.tensor(len(labels) / (2 * np.bincount(labels, minlength=2)), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=FT['lr'], weight_decay=FT['weight_decay'])
    steps = FT['epochs'] * int(np.ceil(len(texts) / FT['batch_size']))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(FT['warmup'] * steps), steps)
    amp = device == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    losses = []
    model.train()
    for epoch in range(FT['epochs']):
        order, total = rng.permutation(len(texts)), 0.0
        for start in range(0, len(texts), FT['batch_size']):
            index = order[start:start + FT['batch_size']]
            batch = tokenizer([texts[i] for i in index], padding=True, truncation=True, max_length=FT['max_length'],
                              return_tensors='pt').to(device)
            target = torch.tensor(labels[index], device=device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), target)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(index)
        losses.append(total / len(texts))

    model.eval()
    keys, score_texts = [], []
    for key in score_keys:
        for t in texts_by_account[key]:
            keys.append(key)
            score_texts.append(prepare(t))
    probability = np.zeros(len(score_texts))
    order = np.argsort([len(t) for t in score_texts])
    with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
        for start in range(0, len(order), 64):
            index = order[start:start + 64]
            batch = tokenizer([score_texts[i] for i in index], padding=True, truncation=True, max_length=FT['max_length'],
                              return_tensors='pt').to(device)
            probability[index] = torch.softmax(model(**batch).logits.float(), dim=-1)[:, 1].cpu().numpy()
    scores = pd.Series(probability).groupby(np.array(keys)).mean().reindex(list(score_keys)).to_numpy()
    del model, optimizer
    if device == 'cuda':
        torch.cuda.empty_cache()
    return scores, losses, len(texts)


def cached_run(name, part, train_keys, train_labels, score_keys):
    # Satu kali pelatihan (satu fold atau seluruh data latih), disimpan agar bisa dilanjutkan bila terhenti
    path = FT_DIR / f"{name.split()[0]}_{part}.npz"
    if path.exists():
        saved = np.load(path, allow_pickle=False)
        if list(saved['keys']) == list(score_keys):
            return saved['scores'], list(saved['losses']), int(saved['n_train']), float(saved['seconds']), True
    model_id, prepare = FT_MODELS[name]
    t0 = time.time()
    scores, losses, n_train = finetune_and_score(model_id, prepare, train_keys, train_labels, score_keys)
    FT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, keys=np.array(score_keys, dtype=str), scores=scores, losses=np.array(losses), n_train=n_train,
             seconds=time.time() - t0)
    return scores, losses, n_train, time.time() - t0, False


folds = list(cv.split(train, y_train, groups))
ft_oof, ft_log = {}, []
for name in FT_MODELS:
    oof = np.zeros(len(train))
    for k, (fit_index, val_index) in enumerate(folds):
        scores, losses, n_train, seconds, cached = cached_run(name, f'fold{k}', train['authorKey'].iloc[fit_index].tolist(),
                                                               y_train[fit_index], train['authorKey'].iloc[val_index].tolist())
        oof[val_index] = scores
        ft_log.append({'Model': name, 'Run': f'fold {k + 1}', 'pesan latih': n_train, 'loss per epoch': ' → '.join(f'{l:.3f}' for l in losses),
                       'detik': round(seconds), 'dari cache': cached})
    ft_oof[name] = oof
    scores, losses, n_train, seconds, cached = cached_run(name, 'full', train['authorKey'].tolist(), y_train, test['authorKey'].tolist())
    ft_log.append({'Model': name, 'Run': 'semua data latih → uji', 'pesan latih': n_train,
                   'loss per epoch': ' → '.join(f'{l:.3f}' for l in losses), 'detik': round(seconds), 'dari cache': cached})
    threshold = best_threshold(y_train, oof)
    cv_table.loc[name] = {'Parameter': f"lr={FT['lr']}, {FT['epochs']} epoch", **metrics(y_train, oof, threshold), 'Ambang': threshold}
    test_table.loc[name] = metrics(y_test, scores, threshold)
    test_scores[name], oof_scores[name] = scores, oof
display(pd.DataFrame(ft_log).set_index(['Model', 'Run']))
display(pd.DataFrame({'PR-AUC CV': cv_table['PR-AUC'], 'PR-AUC uji': test_table['PR-AUC'], 'F1 uji': test_table['F1'],
                      'Presisi uji': test_table['Presisi'], 'Recall uji': test_table['Recall']})
        .loc[list(FT_MODELS) + [M6_NAME, CHOSEN]].astype(float).round(3))
