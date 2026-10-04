# X Collector

The collector uses local Twikit with a manually authenticated Google Chrome X browser session. It does not use the X API and never requests account credentials in chat.

```bash
npm run x:setup
npm run x:login
npm run x:sync
npm run x:status
npm run x:collect
```

`x:login` opens normal Google Chrome with a dedicated collector profile, separate from the main Chrome profile. Complete login there and leave that collector window open, then run `x:sync`. The private session file contains only the `auth_token` and `ct0` cookies needed by Twikit and is stored under `data/private/`.

`x:collect` starts from the supplied post, then stores the root post, replies loaded from its detail view, and the source account's public posts and replies. It runs in a separate headless Chrome profile, so it never opens, changes, or takes focus from a visible Chrome tab. It reads the same public GraphQL responses used by Chrome's X web page; it does not call the official X API. Results are in `data/raw/x/<account>/` as JSON and CSV, with a checkpoint in `progress.json`. Author handles and IDs are deliberately excluded from the stored records.

To collect an account automatically, including comments loaded for each discovered post:

```bash
npm run x:collect -- --account menuembegejelek
```

Each run discovers the account timeline, then processes every currently discovered unprocessed post by default and saves completed post IDs in `progress.json`. Use `--post-limit 25` when you prefer a smaller resumable batch. `--comment-scrolls` controls how far each post's comment thread is expanded.
