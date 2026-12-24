
use std::time::Duration;

pub fn allowed(url: &str, allow: &str) -> bool {
    allow.split(',').map(str::trim).filter(|p| !p.is_empty()).any(|p| url.starts_with(p))
}

fn check(url: &str) -> Result<(), String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("only http:// and https:// URLs are supported".into());
    }
    if url.split('/').nth(2).is_some_and(|host| host.contains('@')) {
        return Err("credentials in the URL are not accepted".into());
    }
    Ok(())
}

pub async fn post_json(url: &str, body: &str) -> Result<u16, String> {
    let allow = std::env::var("TONEFOLD_PUSH_ALLOW").unwrap_or_default();
    if !allowed(url, &allow) {
        return Err("push refused: set TONEFOLD_PUSH_ALLOW to a comma-separated list of allowed URL prefixes".into());
    }
    check(url)?;
    let (url, body) = (url.to_string(), body.to_string());
    tokio::task::spawn_blocking(move || {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(5)))
            .max_redirects(0)
            .http_status_as_error(false)
            .build()
            .into();
        agent.post(&url).header("Content-Type", "application/json").send(body.as_bytes()).map(|r| r.status().as_u16()).map_err(|e| format!("push to {url}: {e}"))
    })
    .await
    .map_err(|e| e.to_string())?
}

pub async fn fetch_bytes(url: &str) -> Result<Vec<u8>, String> {
    check(url)?;
    let url = url.to_string();
    tokio::task::spawn_blocking(move || {
        let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(5))).max_redirects(0).build().into();
        let mut resp = agent.get(&url).call().map_err(|e| format!("fetch {url}: {e}"))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(format!("fetch {url}: HTTP {status}"));
        }
        resp.body_mut().read_to_vec().map_err(|e| format!("fetch {url}: {e}"))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    static ENV: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[test]
    fn allow_list_and_url_checks() {
        assert!(!allowed("http://localhost:4318/v1/logs", ""));
        assert!(allowed("http://localhost:4318/v1/logs", "http://localhost:4318/, https://hooks.example.com/"));
        assert!(!allowed("http://169.254.169.254/latest", "http://localhost:4318/"));
        assert!(!allowed("https://hooks.example.com.evil.net/", "https://hooks.example.com/"), "the prefix must end at a path boundary");
        assert!(check("https://example.com/x").is_ok() && check("http://localhost:1/x").is_ok());
        assert!(check("ftp://x").is_err() && check("http://user@host/").is_err() && check("https://u:p@host/").is_err());
    }

    #[tokio::test]
    async fn posts_to_an_allowed_local_listener_and_refuses_otherwise() {
        let _g = ENV.lock().await;
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let mut n = 0;
            while !buf[..n].ends_with(br#"{"a":1}"#) {
                let read = s.read(&mut buf[n..]).await.unwrap();
                assert!(read > 0, "the request ended early");
                n += read;
            }
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n").await.unwrap();
            String::from_utf8_lossy(&buf[..n]).into_owned()
        });
        let url = format!("http://{addr}/v1/logs");
        std::env::remove_var("TONEFOLD_PUSH_ALLOW");
        assert!(post_json(&url, "{}").await.unwrap_err().contains("refused"));
        std::env::set_var("TONEFOLD_PUSH_ALLOW", format!("http://{addr}/"));
        assert_eq!(post_json(&url, r#"{"a":1}"#).await.unwrap(), 200);
        let got = server.await.unwrap();
        assert!(got.starts_with("POST /v1/logs HTTP/1.1") && got.to_lowercase().contains("content-type: application/json") && got.ends_with(r#"{"a":1}"#), "{got}");
        std::env::remove_var("TONEFOLD_PUSH_ALLOW");
    }

    #[tokio::test]
    async fn redirects_are_not_followed() {
        let _g = ENV.lock().await;
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = s.read(&mut buf).await.unwrap();
            s.write_all(b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:9/elsewhere\r\nContent-Length: 0\r\n\r\n").await.unwrap();
        });
        std::env::set_var("TONEFOLD_PUSH_ALLOW", format!("http://{addr}/"));
        assert_eq!(post_json(&format!("http://{addr}/hook"), "{}").await.unwrap(), 302);
        std::env::remove_var("TONEFOLD_PUSH_ALLOW");
    }

    #[tokio::test]
    #[ignore]
    async fn live_https_post() {
        let _g = ENV.lock().await;
        std::env::set_var("TONEFOLD_PUSH_ALLOW", "https://httpbin.org/");
        let code = post_json("https://httpbin.org/post", r#"{"tonefold":"tls check"}"#).await.unwrap();
        assert_eq!(code, 200);
        std::env::remove_var("TONEFOLD_PUSH_ALLOW");
    }
}
