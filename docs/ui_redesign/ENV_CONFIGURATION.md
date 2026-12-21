# `.env` Configuration & Fail-Closed Credential Policy

## 1. Environment Variables

Template documented in [`.env.example`](file:///E:/AI%20inside%20AI/.env.example) (actual secrets stay exclusively in the gitignored local `.env` file and are never printed in docs, logs, or responses):

```env
PASS1_PASSWORD=<csprng_secret_1>
PASS2_PASSWORD=<csprng_secret_2>
PASS3_PASSWORD=<csprng_secret_3>
```

CORS origins default in [`backend/app/core/config.py`](file:///E:/AI%20inside%20AI/backend/app/core/config.py) to:
- `http://127.0.0.1:5173` / `http://localhost:5173` (`chat-app`)
- `http://127.0.0.1:5174` / `http://localhost:5174` (`neural-visualizer-scalable`)
- `http://127.0.0.1:5175` / `http://localhost:5175` (`neural-visualizer-full`)

## 2. Fail-Closed Startup Rules

[`load_env_command_passwords()`](file:///E:/AI%20inside AI/backend/app/security/env_commands.py) enforces:
1. All three variables (`PASS1_PASSWORD`, `PASS2_PASSWORD`, `PASS3_PASSWORD`) must be present when `strict=True`.
2. None may match placeholder tokens (`""`, `"change_this_password"`, `"changeme"`, `"password"`, `"pass1"`, `"pass2"`, `"pass3"`).
3. Every password must be at least `8` characters after trimming whitespace.
4. All three passwords must be strictly distinct (`len(set(cleaned)) == 3`).
5. Every valid password is immediately passed to `register_runtime_secret()` for automated log masking.
