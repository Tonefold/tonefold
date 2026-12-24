
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    Caller,
    AiAgent,
    HumanAgent,
}

impl Role {
    pub fn parse(s: &str) -> Option<Role> {
        match s.to_ascii_lowercase().as_str() {
            "caller" | "customer" | "user" => Some(Role::Caller),
            "ai_agent" | "ai" | "bot" | "agent" => Some(Role::AiAgent),
            "human_agent" | "human" | "employee" => Some(Role::HumanAgent),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Role::Caller => "caller",
            Role::AiAgent => "agent",
            Role::HumanAgent => "human_agent",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Compliance {
    pub human_agent_prosody: bool,
    pub cross_call_baselines: bool,
    pub allow_labels: bool,
    pub reveal_dtmf: bool,
    pub region: String,
}

impl Default for Compliance {
    fn default() -> Self {
        Self { human_agent_prosody: false, cross_call_baselines: false, allow_labels: false, reveal_dtmf: false, region: "unspecified".into() }
    }
}

impl Compliance {
    pub fn prosody_allowed(&self, role: Role) -> bool {
        role != Role::HumanAgent || self.human_agent_prosody
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn defaults_protect_employees() {
        let c = Compliance::default();
        assert!(c.prosody_allowed(Role::Caller) && c.prosody_allowed(Role::AiAgent));
        assert!(!c.prosody_allowed(Role::HumanAgent));
        assert!(Compliance { human_agent_prosody: true, ..c }.prosody_allowed(Role::HumanAgent));
        assert_eq!(Role::parse("Customer"), Some(Role::Caller));
        assert_eq!(Role::parse("nope"), None);
    }
}
