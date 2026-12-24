
pub trait Context {
    fn number(&self, field: &str) -> Option<f64>;
    fn string(&self, field: &str) -> Option<&str>;
}

#[derive(Clone, Debug, PartialEq)]
pub enum Term {
    Field(String),
    Num(f64),
    BinOp(Box<Term>, char, Box<Term>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum CmpOp {
    Ge,
    Le,
    Gt,
    Lt,
    Eq,
    Ne,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Cmp(Term, CmpOp, Term),
    In(String, Vec<String>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
}

impl Term {
    fn eval(&self, ctx: &dyn Context) -> Option<f64> {
        match self {
            Term::Field(f) => ctx.number(f),
            Term::Num(n) => Some(*n),
            Term::BinOp(a, op, b) => {
                let (a, b) = (a.eval(ctx)?, b.eval(ctx)?);
                Some(match op {
                    '*' => a * b,
                    '+' => a + b,
                    '-' => a - b,
                    _ => unreachable!(),
                })
            }
        }
    }
}

impl Expr {
    pub fn eval(&self, ctx: &dyn Context) -> bool {
        match self {
            Expr::Cmp(a, op, b) => match (a.eval(ctx), b.eval(ctx)) {
                (Some(a), Some(b)) => match op {
                    CmpOp::Ge => a >= b,
                    CmpOp::Le => a <= b,
                    CmpOp::Gt => a > b,
                    CmpOp::Lt => a < b,
                    CmpOp::Eq => a == b,
                    CmpOp::Ne => a != b,
                },
                _ => false,
            },
            Expr::In(field, options) => ctx.string(field).is_some_and(|v| options.iter().any(|o| o == v)),
            Expr::And(a, b) => a.eval(ctx) && b.eval(ctx),
            Expr::Or(a, b) => a.eval(ctx) || b.eval(ctx),
            Expr::Not(a) => !a.eval(ctx),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    LBracket,
    RBracket,
    LParen,
    RParen,
    Comma,
    Op(String),
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '[' => {
                toks.push(Tok::LBracket);
                i += 1;
            }
            ']' => {
                toks.push(Tok::RBracket);
                i += 1;
            }
            '(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            ',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            '*' | '+' => {
                toks.push(Tok::Op(c.to_string()));
                i += 1;
            }
            '-' => {
                toks.push(Tok::Op("-".into()));
                i += 1;
            }
            '>' | '<' | '=' | '!' => {
                let mut op = c.to_string();
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    op.push('=');
                    i += 2;
                } else {
                    i += 1;
                }
                if op == "=" || op == "!" {
                    return Err(format!("unsupported operator '{op}' at position {i}"));
                }
                toks.push(Tok::Op(op));
            }
            d if d.is_ascii_digit() => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let num: f64 = chars[start..i].iter().collect::<String>().parse().map_err(|_| "bad number".to_string())?;
                if i < chars.len() && chars[i].is_alphabetic() {
                    let ustart = i;
                    while i < chars.len() && chars[i].is_alphabetic() {
                        i += 1;
                    }
                    let unit: String = chars[ustart..i].iter().collect();
                    if !matches!(unit.as_str(), "dB" | "s" | "db") && unit != "%" {
                    }
                }
                if i < chars.len() && chars[i] == '%' {
                    i += 1;
                }
                toks.push(Tok::Num(num));
            }
            a if a.is_alphabetic() || a == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                toks.push(Tok::Ident(chars[start..i].iter().collect()));
            }
            other => return Err(format!("unexpected character '{other}' at position {i}")),
        }
    }
    Ok(toks)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        self.pos += 1;
        t
    }
    fn eat_ident(&mut self, word: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Ident(w)) if w == word) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_and()?;
        while self.eat_ident("or") {
            let right = self.parse_and()?;
            left = Expr::Or(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_unary()?;
        while self.eat_ident("and") {
            let right = self.parse_unary()?;
            left = Expr::And(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.eat_ident("not") {
            return Ok(Expr::Not(Box::new(self.parse_unary()?)));
        }
        self.parse_atom()
    }

    fn parse_atom(&mut self) -> Result<Expr, String> {
        if matches!(self.peek(), Some(Tok::LParen)) {
            self.next();
            let e = self.parse_expr()?;
            match self.next() {
                Some(Tok::RParen) => return Ok(e),
                other => return Err(format!("expected ')', got {other:?}")),
            }
        }
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Result<Expr, String> {
        let left = self.parse_term()?;
        match self.peek() {
            Some(Tok::Ident(w)) if w == "in" => {
                self.next();
                let field = match left {
                    Term::Field(f) => f,
                    other => return Err(format!("'in' needs a field on the left, got {other:?}")),
                };
                match self.next() {
                    Some(Tok::LBracket) => {}
                    other => return Err(format!("expected '[' after 'in', got {other:?}")),
                }
                let mut options = Vec::new();
                loop {
                    match self.next() {
                        Some(Tok::Ident(w)) => options.push(w),
                        other => return Err(format!("expected identifier in list, got {other:?}")),
                    }
                    match self.peek() {
                        Some(Tok::Comma) => {
                            self.next();
                        }
                        Some(Tok::RBracket) => {
                            self.next();
                            break;
                        }
                        other => return Err(format!("expected ',' or ']', got {other:?}")),
                    }
                }
                Ok(Expr::In(field, options))
            }
            Some(Tok::Op(op)) if matches!(op.as_str(), ">=" | "<=" | ">" | "<" | "==" | "!=") => {
                let op = op.clone();
                self.next();
                let right = self.parse_term()?;
                let cmp = match op.as_str() {
                    ">=" => CmpOp::Ge,
                    "<=" => CmpOp::Le,
                    ">" => CmpOp::Gt,
                    "<" => CmpOp::Lt,
                    "==" => CmpOp::Eq,
                    "!=" => CmpOp::Ne,
                    _ => unreachable!(),
                };
                Ok(Expr::Cmp(left, cmp, right))
            }
            other => Err(format!("expected a comparison operator or 'in', got {other:?}")),
        }
    }

    fn parse_term(&mut self) -> Result<Term, String> {
        let mut left = self.parse_factor()?;
        loop {
            match self.peek() {
                Some(Tok::Op(op)) if matches!(op.as_str(), "*" | "+" | "-") => {
                    let op_char = op.chars().next().unwrap();
                    self.next();
                    let right = self.parse_factor()?;
                    left = Term::BinOp(Box::new(left), op_char, Box::new(right));
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_factor(&mut self) -> Result<Term, String> {
        match self.next() {
            Some(Tok::Ident(name)) => Ok(Term::Field(name)),
            Some(Tok::Num(n)) => Ok(Term::Num(n)),
            Some(Tok::Op(op)) if op == "-" => {
                let inner = self.parse_factor()?;
                Ok(Term::BinOp(Box::new(Term::Num(0.0)), '-', Box::new(inner)))
            }
            Some(Tok::LParen) => {
                let t = self.parse_term()?;
                match self.next() {
                    Some(Tok::RParen) => Ok(t),
                    other => Err(format!("expected ')', got {other:?}")),
                }
            }
            other => Err(format!("expected a field or number, got {other:?}")),
        }
    }
}

pub fn parse(src: &str) -> Result<Expr, String> {
    let toks = tokenize(src)?;
    let mut p = Parser { toks, pos: 0 };
    let e = p.parse_expr()?;
    if p.pos != p.toks.len() {
        return Err(format!("unexpected trailing tokens at {}: {:?}", p.pos, &p.toks[p.pos..]));
    }
    Ok(e)
}
