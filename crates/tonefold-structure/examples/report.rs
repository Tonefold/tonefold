mod support;
use std::time::Instant;
use tonefold_structure::*;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bars = !args.iter().any(|a| a == "--nobars");
    let time = args.iter().any(|a| a == "--time");
    let mut files: Vec<std::path::PathBuf> = args.iter().filter(|a| !a.starts_with("--")).map(Into::into).collect();
    if files.is_empty() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples");
        files = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "mp3")).collect();
        files.sort();
    }
    for f in files {
        let p = support::prepare(&f);
        let inp = p.inputs(bars);
        let o = Options::default();
        let s = analyze(&inp, &o);
        println!("== {} ({:.0}s, {} beats, grid {:?} n={})", f.file_name().unwrap().to_string_lossy(), p.seconds, p.beats_s.len(), s.grid.unit, s.grid.len());
        println!("  story: {}", s.story);
        for x in &s.sections.sections {
            println!("  {:>6.1}-{:>6.1}s {} {:<9} str={:.2}  {}", x.t_start, x.t_end, x.letter, x.label_guess, x.boundary_strength, x.rule);
        }
        let ev = |k: events::Kind| s.events.iter().filter(|e| e.kind == k).map(|e| format!("{:.0}s({:.2})", e.t, e.strength)).collect::<Vec<_>>().join(" ");
        for k in [events::Kind::Drop, events::Kind::Buildup, events::Kind::Breakdown, events::Kind::Peak, events::Kind::Silence, events::Kind::VocalIn, events::Kind::VocalOut, events::Kind::Repeat, events::Kind::Surprise] {
            println!("  {:<9} {}", k.as_str(), ev(k));
        }
        let lay = |k: events::Kind| s.events.iter().filter(|e| e.kind == k).count();
        println!("  layer_in {} layer_out {}", lay(events::Kind::LayerIn), lay(events::Kind::LayerOut));
        println!("  vocal share {:.2} first_entry {:?} (experimental)", s.vocal.vocal_share, s.vocal.first_entry.map(|u| s.grid.t[u]));
        if let Some(m) = &s.melody {
            println!("  melody {}..{} median {} conf {:.2} voiced {:.2}", m.low_note, m.high_note, m.register_note, m.confidence, m.voiced_fraction);
        }
        if args.iter().any(|a| a == "--features") {
            let f = &s.vocal.features;
            let col = |i: usize| { let mut v: Vec<f32> = f.iter().map(|r| r[i]).collect(); v.sort_by(|a, b| a.partial_cmp(b).unwrap()); [v[v.len() / 10], v[v.len() / 2], v[v.len() * 9 / 10]] };
            println!("  FEAT {} fluct {:.2?} flat1 {:.2?} flat2 {:.2?} contr {:.2?} vv {:.2?}", f.len(), col(0), col(1), col(2), col(3), col(4));
        }
        if args.iter().any(|a| a == "--curves") {
            let c = &s.curves;
            println!("  bar   t    loud   low   mid  high bright dens  act  nov  vocal");
            for k in 0..s.grid.len() {
                println!("  {:>3} {:>6.1} {:>6.1} {:>5.1} {:>5.1} {:>5.1} {:>6.0} {:>4.0} {:>5.2} {:>4.2} {:>5.2}", k + 1, c.t[k], c.loud[k], c.low[k], c.mid[k], c.high[k], c.bright[k], c.density[k], c.activity[k], c.novelty[k], s.vocal.likelihood[k]);
            }
        }
        if time {
            let g = &s.grid;
            let loud = grid::Loud::new(&p.sub);
            let mut best = [f64::MAX; 9];
            for _ in 0..5 {
                let t = Instant::now();
                let _ = analyze(&inp, &o);
                best[0] = best[0].min(ms(t));
                let t = Instant::now();
                let f = sections::features(&p.mel, &p.beats_s, &p.chroma);
                best[1] = best[1].min(ms(t));
                let t = Instant::now();
                let m = sections::ssm(&f, false);
                best[2] = best[2].min(ms(t));
                let t = Instant::now();
                let _ = sections::novelty(&m, f.n);
                best[3] = best[3].min(ms(t));
                let t = Instant::now();
                let _ = sections::analyze(&p.mel, &p.beats_s, &p.chroma, g, &loud, false, None);
                best[4] = best[4].min(ms(t));
                let t = Instant::now();
                let _ = repeats::analyze(&p.chroma, g.bpb);
                best[5] = best[5].min(ms(t));
                let t = Instant::now();
                let _ = vocal::analyze(&p.mel, g);
                best[6] = best[6].min(ms(t));
                let t = Instant::now();
                let _ = melody::track(&p.mono_b, p.fs_b);
                best[7] = best[7].min(ms(t));
                let t = Instant::now();
                let fs = curves::FrameSeries::new(&p.mel);
                let c = curves::build(g, &fs, &loud, &p.onset, &s.sections.novelty);
                let d = events::drops(&c, g);
                let _ = (events::buildups(&c, g, &d), events::arc_events(&c, g), events::layers(&c, g), events::silences(&p.sub, g));
                best[8] = best[8].min(ms(t));
            }
            println!("  best-of-5 ms: analyze total {:.2} | sections {:.2} (features {:.2}, ssm {:.2}, novelty {:.2}) repeats {:.2} vocal {:.2} melody-track {:.2} curves+events {:.2}", best[0], best[4], best[1], best[2], best[3], best[5], best[6], best[7], best[8]);
        }
    }
}
