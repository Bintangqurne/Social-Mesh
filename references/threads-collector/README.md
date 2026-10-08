# Threads Collector

Read-only Python collector for public Threads posts and replies. It reuses a manually authenticated local Chrome profile, observes Threads web JSON responses, expands replies, and stores post text, engagement counts, and a pseudonymous `authorKey` per author. Usernames, names, and avatars are not stored; `accounts.json` keeps only verification, privacy, and handle-shape features.

Run from the parent Judol Dataset Builder repository:

```bash
npm run threads:setup
npm run threads:login
npm run threads:collect -- --url "https://www.threads.com/@account/post/CODE"
```

To find posts by topic and add them to `data/input/threads-posts.txt`:

```bash
references/threads-collector/.venv/Scripts/python references/threads-collector/find_posts.py --query "Rocky Gerung" --append
```

Link `https://www.threads.com/share/...` juga didukung. Collector menyelesaikannya di browser yang sudah login, lalu menyimpan post dan reply yang benar-benar termuat tanpa menggunakan API Threads.

The browser session is stored under `data/private/threads-browser-profile/`. Results are stored under `data/raw/threads/`. Neither location is tracked by Git.
