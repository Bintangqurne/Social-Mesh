# X Collector

The collector uses a manually authenticated Google Chrome X browser session. It does not use the X API and never requests account credentials in chat.

```bash
npm run x:setup
npm run x:login
npm run x:sync
npm run x:status
npm run x:collect
```

`x:login` opens normal Google Chrome with a dedicated collector profile, separate from the main Chrome profile. Complete login there and leave that collector window open, then run `x:sync`. The private session file contains only the `auth_token` and `ct0` cookies and is stored under `data/private/`.

`x:collect` starts from the supplied post, then stores the root post, replies loaded from its detail view, and the source account's public posts and replies. It runs in a separate headless Chrome profile, so it never opens, changes, or takes focus from a visible Chrome tab. It reads the same public GraphQL responses used by Chrome's X web page; it does not call the official X API. Results are in `data/raw/x/<account>/` as JSON and CSV, with a checkpoint in `progress.json`. Author handles, names, bios, and IDs are not stored. Each record carries a pseudonymous `authorKey` (salted hash of the account ID), and `accounts.json` holds one snapshot per author: account creation date, follower/following/post counts, verification, default avatar, and handle/bio shape features. See `docs/negative-segments.md`.

To collect by topic instead of by account, search X and collect the replies of the most-replied results:

```bash
npm run x:search -- --query "Rocky Gerung" --scrolls 12 --reply-posts 3
```

Results go to `data/raw/x/search-<query>/`. X returns the posting client (`clientSource`) for only part of the replies loaded from a post's detail page, and never for search results.

To collect an account automatically, including comments loaded for each discovered post:

```bash
npm run x:collect -- --account menuembegejelek
```

Each run discovers the account timeline, then processes every currently discovered unprocessed post by default and saves completed post IDs in `progress.json`. Use `--post-limit 25` when you prefer a smaller resumable batch. `--comment-scrolls` controls how far each post's comment thread is expanded.
