# ml_streamlit_template

Example:
![How it works](<docs/Screenshot 2024-12-12 at 3.29.08 PM.png>)

The command to run directly on local machine is `streamlit run app.py --server.port=8501` or `streamlit run app.py`

Alternatively, you can use `docker compose build` and `docker compose up -d` for local deployment

## Connection settings

The video travels over WebRTC. By default the app only uses Google's public STUN server, which is enough on your own machine and on most home networks. Strict firewalls, company proxies and some hosting platforms block such direct connections, and the app then reports that the video stream did not connect. To support those networks, add a TURN server, which relays the video.

| Setting | Example | Meaning |
| --- | --- | --- |
| `STUN_URLS` | `stun:stun.example.com:3478` | Replaces the default STUN server |
| `TURN_URLS` | `turn:turn.example.com:443?transport=tcp` | Your TURN server |
| `TURN_USERNAME` | `user` | Required with `TURN_URLS` |
| `TURN_PASSWORD` | `secret` | Required with `TURN_URLS` |

Set them as environment variables (`docker compose` passes them on) or as top-level entries in `.streamlit/secrets.toml`, which is also where Streamlit Community Cloud keeps an app's secrets:

```toml
TURN_URLS = "turn:turn.example.com:443?transport=tcp"
TURN_USERNAME = "user"
TURN_PASSWORD = "secret"
```

- Separate several URLs with commas. Browsers try all of them, but the app's server only uses the first STUN and the first TURN URL.
- The TURN username and password are sent to every visitor's browser, so use credentials made only for this app.
- Browsers only allow camera access on `https://` pages and on `localhost`.
