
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
