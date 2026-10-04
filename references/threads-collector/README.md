# Threads Collector

Read-only Python collector for public Threads posts and replies. It reuses a manually authenticated local Chrome profile, observes Threads web JSON responses, expands replies, and stores only post text and non-identifying metadata.

Run from the parent Judol Dataset Builder repository:

```bash
npm run threads:setup
npm run threads:login
npm run threads:collect -- --url "https://www.threads.com/@account/post/CODE"
```

Link `https://www.threads.com/share/...` juga didukung. Collector menyelesaikannya di browser yang sudah login, lalu menyimpan post dan reply yang benar-benar termuat tanpa menggunakan API Threads.

The browser session is stored under `data/private/threads-browser-profile/`. Results are stored under `data/raw/threads/`. Neither location is tracked by Git.
