mod metrics;
mod speech;
use std::{path::Path, time::Instant};

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("speech-synth") => {
            let ok = speech::synth();
            if args.next().as_deref() == Some("--strict") && !ok {
                std::process::exit(1);
            }
        }
        Some("speech-eval") => {
            let m = args.next().expect("manifest.json");
            let rest: Vec<String> = args.collect();
            let after = |flag: &str| rest.iter().position(|a| a == flag).and_then(|i| rest.get(i + 1)).map(String::as_str);
            speech::eval_manifest(&m, !rest.iter().any(|a| a == "--no-words"), after("--split"), after("--tune"));
        }
        Some("speech-bench") => speech::bench(),
        Some("speech-repeat-report") => speech::repeat_report(),
        Some("speech-mono") => {
            let m = args.next().expect("manifest.json");
            let rest: Vec<String> = args.collect();
            let after = |flag: &str| rest.iter().position(|a| a == flag).and_then(|i| rest.get(i + 1)).map(String::as_str);
            speech::mono_mixed(&m, after("--split"));
        }
        Some("speech-miss") => {
            let m = args.next().expect("manifest.json");
            let rest: Vec<String> = args.collect();
            let after = |flag: &str| rest.iter().position(|a| a == flag).and_then(|i| rest.get(i + 1)).map(String::as_str);
            speech::overlap_misses(&m, after("--split"), after("--tune"));
        }
        Some("speech-fp") => {
            let m = args.next().expect("manifest.json");
            let rest: Vec<String> = args.collect();
            let after = |flag: &str| rest.iter().position(|a| a == flag).and_then(|i| rest.get(i + 1)).map(String::as_str);
            speech::false_positives(&m, after("--split"), after("--tune"));
        }
        Some("speech-debug") => {
            let m = args.next().expect("manifest.json");
            speech::debug_manifest(&m, args.next().and_then(|v| v.parse().ok()));
        }
        Some("decode") => {
            for f in args {
                let t = Instant::now();
                let d = tonefold_decode::decode_file(Path::new(&f)).unwrap_or_else(|e| panic!("{f}: {e}"));
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let peak = d.planes.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
                println!("{}\t{}\t{}\t{}\t{:.4}\t{:.1}\t{}", f, d.frames(), d.rate, d.planes.len(), peak, ms, d.skipped_packets);
            }
        }
        Some("card") => {
            use tonefold_music::render::{render, For, Options, Tier};
            let f = args.next().expect("file");
            let tier = match args.next().as_deref() { Some("brief") => Tier::Brief, Some("full") => Tier::Full, _ => Tier::Standard };
            let audience = match args.next().as_deref() { Some("audio") => For::Audio, Some("small") => For::Small, _ => For::Text };
            let a = tonefold_music::analyze_file(Path::new(&f)).expect("analyze");
            println!("{}", render(&a, &Options { tier, audience, ..Options::default() }));
        }
        Some("full") => {
            for f in args {
                let mut best: Option<tonefold_music::Analysis> = None;
                let mut best_ms = f64::MAX;
                for _ in 0..5 {
                    let t = Instant::now();
                    let a = tonefold_music::analyze_file(Path::new(&f)).expect("analyze");
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    if ms < best_ms {
                        best_ms = ms;
                        best = Some(a);
                    }
                }
                let a = best.unwrap();
                println!("{f}: {:.1}s  TOTAL {best_ms:.0} ms  [{}]", a.seconds, a.timings.iter().map(|(n, ms)| format!("{n} {ms:.0}")).collect::<Vec<_>>().join(", "));
            }
        }
        Some("total") => {
            let f = args.next().expect("file");
            let mut best: Vec<(String, f64)> = Vec::new();
            for _ in 0..5 {
                let mut stages = Vec::new();
                let mut lap = Instant::now();
                let mut mark = |name: &str, stages: &mut Vec<(String, f64)>| {
                    stages.push((name.to_string(), lap.elapsed().as_secs_f64() * 1e3));
                    lap = Instant::now();
                };
                let d = tonefold_decode::decode_file_parallel(Path::new(&f)).expect("decode");
                mark("decode", &mut stages);
                let m = tonefold_dsp::measure(&d.planes, d.rate, false);
                mark("measure", &mut stages);
                let t = tonefold_dsp::tonal::analyze(&d.planes, d.rate);
                mark("tonal", &mut stages);
                let mono = tonefold_dsp::pyramid::mono(&d.planes);
                let b = tonefold_dsp::pyramid::decimate2(&mono);
                mark("halfband", &mut stages);
                let lm = tonefold_dsp::pyramid::log_mel(&b, d.rate as f64 / 2.0);
                mark("log-mel", &mut stages);
                let r = tonefold_dsp::rhythm::analyze(&lm);
                mark("rhythm", &mut stages);
                std::hint::black_box((&m, &t, &r));
                if best.is_empty() || stages.iter().map(|s| s.1).sum::<f64>() < best.iter().map(|s| s.1).sum::<f64>() {
                    best = stages;
                }
            }
            let total: f64 = best.iter().map(|s| s.1).sum();
            println!("{f}: {} = {total:.0} ms (budget 100 ms incl. stages not built yet)", best.iter().map(|(n, ms)| format!("{n} {ms:.0}")).collect::<Vec<_>>().join(" + "));
        }
        Some("drumdump") => {
            use std::io::Write;
            let (out, adir) = (args.next().expect("out.csv"), args.next().expect("audio dir"));
            let mut files: Vec<_> = std::fs::read_dir(&adir).expect("audio").filter_map(|e| e.ok()).map(|e| e.path())
                .filter(|p| p.extension().and_then(|x| x.to_str()).is_some_and(|x| matches!(x, "wav" | "mp3" | "flac"))).collect();
            files.sort();
            let mut w = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
            writeln!(w, "file,voice,t,conf,experimental").unwrap();
            let (mut ok, mut bad) = (0usize, 0usize);
            for f in &files {
                let Ok(a) = tonefold_music::analyze_file(f) else { bad += 1; continue };
                let fps = a.rhythm.fps;
                let d = &a.groove.drums;
                for h in &d.hits {
                    let v = match h.voice { tonefold_groove::drums::Voice::Kick => "KD", tonefold_groove::drums::Voice::Snare => "SD", tonefold_groove::drums::Voice::Hat => "HH" };
                    let ci = h.voice as usize;
                    writeln!(w, "{},{v},{:.4},{:.3},{}", f.file_name().unwrap().to_string_lossy(), h.t / fps, d.conf[ci], d.experimental).unwrap();
                }
                ok += 1;
            }
            eprintln!("done: {ok} tracks, {bad} failed -> {out}");
        }
        Some("chromadump") => {
            use std::io::Write;
            let (out, ann, adir) = (args.next().expect("out"), args.next().expect("ann"), args.next().expect("audio"));
            std::fs::create_dir_all(&out).unwrap();
            let mut files: Vec<_> = std::fs::read_dir(&adir).expect("audio").filter_map(|e| e.ok()).map(|e| e.path())
                .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("mp3")).collect();
            files.sort();
            let mut index = std::fs::File::create(format!("{out}/index.csv")).unwrap();
            writeln!(index, "stem,key,n_beats").unwrap();
            let (mut ok, mut skipped) = (0usize, 0usize);
            for (i, f) in files.iter().enumerate() {
                let stem = f.file_stem().unwrap().to_string_lossy().to_string();
                let Ok(label) = std::fs::read_to_string(format!("{ann}/{stem}.key")) else { skipped += 1; continue };
                let Ok(a) = tonefold_music::analyze_file(f) else { skipped += 1; continue };
                let bc = &a.harmony.beat_chroma;
                if bc.len() < 8 {
                    skipped += 1;
                    continue;
                }
                let mut w = std::io::BufWriter::new(std::fs::File::create(format!("{out}/{stem}.bin")).unwrap());
                w.write_all(&(bc.len() as u32).to_le_bytes()).unwrap();
                for (t, b) in bc {
                    for v in t.iter().chain(b.iter()) {
                        w.write_all(&v.to_le_bytes()).unwrap();
                    }
                }
                writeln!(index, "{stem},{},{}", label.trim().replace(',', ";"), bc.len()).unwrap();
                ok += 1;
                if (i + 1) % 200 == 0 {
                    eprintln!("[{}/{}] ok {ok} skipped {skipped}", i + 1, files.len());
                }
            }
            eprintln!("done: {ok} tracks, {skipped} skipped -> {out}");
        }
        Some("giantsteps") => {
            let dir = args.next().unwrap_or_else(|| "data/keys/giantsteps_key/giantsteps-key-dataset-master".into());
            let tonic = |s: &str| -> Option<(i32, bool)> {
                let s = s.trim();
                let (note, mode) = s.rsplit_once(' ')?;
                let minor = match mode.to_ascii_lowercase().as_str() { "minor" | "min" => true, "major" | "maj" => false, _ => return None };
                let n = note.trim();
                let base = match n.as_bytes().first()?.to_ascii_uppercase() { b'C' => 0, b'D' => 2, b'E' => 4, b'F' => 5, b'G' => 7, b'A' => 9, b'B' => 11, _ => return None };
                let acc: i32 = n[1..].chars().map(|c| match c { '#' => 1, 'b' => -1, _ => 0 }).sum();
                Some((((base + acc) % 12 + 12) % 12, minor))
            };
            let score = |(rt, rm): (i32, bool), (et, em): (i32, bool)| -> f64 {
                let d = ((et - rt) % 12 + 12) % 12;
                if d == 0 && em == rm { 1.0 }
                else if d == 7 && em == rm { 0.5 }
                else if d == 5 && em == rm { 0.5 }
                else if !rm && em && d == 9 { 0.3 }
                else if rm && !em && d == 3 { 0.3 }
                else if d == 0 && em != rm { 0.2 }
                else { 0.0 }
            };
            let adir = format!("{dir}/audio");
            let mut files: Vec<_> = std::fs::read_dir(&adir).expect("audio dir").filter_map(|e| e.ok()).map(|e| e.path())
                .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("mp3")).collect();
            files.sort();
            let (mut n, mut exact, mut weighted, mut unparsed, mut ms) = (0usize, 0usize, 0.0f64, 0usize, 0.0f64);
            let mut cbins = vec![(0usize, 0usize, 0.0f64); 10];
            let mut conf: std::collections::BTreeMap<&str, usize> = Default::default();
            for f in &files {
                let stem = f.file_stem().unwrap().to_string_lossy().to_string();
                let kp = format!("{dir}/annotations/key/{stem}.key");
                let Ok(txt) = std::fs::read_to_string(&kp) else { continue };
                let refs: Vec<(i32, bool)> = txt.split('/').filter_map(|x| tonic(x)).collect();
                if refs.is_empty() {
                    unparsed += 1;
                    continue;
                }
                let t0 = Instant::now();
                let Ok(a) = tonefold_music::analyze_file(f) else { continue };
                ms += t0.elapsed().as_secs_f64() * 1e3;
                let est = (a.harmony.key.tonic as i32, a.harmony.key.minor);
                let best = refs.iter().map(|r| score(*r, est)).fold(0.0f64, f64::max);
                n += 1;
                exact += (best >= 1.0) as usize;
                weighted += best;
                *conf.entry(match best { x if x >= 1.0 => "exact", x if x >= 0.5 => "fifth", x if x >= 0.3 => "relative", x if x >= 0.2 => "parallel", _ => "wrong" }).or_default() += 1;
                let cb = &mut cbins[((a.harmony.key.clarity * 10.0) as usize).min(9)];
                cb.0 += 1;
                cb.1 += (best >= 1.0) as usize;
                cb.2 += best;
            }
            println!("giantsteps n={n} (unparsed refs {unparsed})  exact {:.1}%  MIREX weighted {:.1}%  | {:.0} ms/track", 100.0 * exact as f64 / n as f64, 100.0 * weighted / n as f64, ms / n as f64);
            println!("breakdown: {conf:?}");
            println!("clarity bin -> (#tracks, exact %, MIREX %)  [cumulative above the bin: #, exact %]");
            for (i, &(bn, be, bw)) in cbins.iter().enumerate() {
                if bn == 0 {
                    continue;
                }
                let (cn, ce): (usize, usize) = cbins[i..].iter().fold((0, 0), |(a, b), &(x, y, _)| (a + x, b + y));
                println!("  {:.1}-{:.1}: ({bn:4}, {:5.1}%, {:5.1}%)   >= {:.1}: ({cn:4}, {:5.1}%)",
                    i as f32 / 10.0, (i + 1) as f32 / 10.0, 100.0 * be as f64 / bn as f64, 100.0 * bw / bn as f64,
                    i as f32 / 10.0, 100.0 * ce as f64 / cn as f64);
            }
        }
        Some("corpus") => {
            use std::io::Write;
            let out = args.next().expect("out.csv");
            let dirs: Vec<String> = args.collect();
            let mut files: Vec<std::path::PathBuf> = Vec::new();
            for d in &dirs {
                let mut v: Vec<_> = std::fs::read_dir(d).expect("dir").filter_map(|e| e.ok()).map(|e| e.path())
                    .filter(|p| p.extension().and_then(|x| x.to_str()).is_some_and(|x| matches!(x, "mp3" | "wav" | "flac" | "ogg" | "m4a"))).collect();
                v.sort();
                files.extend(v);
            }
            let cols = tonefold_music::corpus::COLUMNS;
            let mut w = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
            writeln!(w, "file,{}", cols.join(",")).unwrap();
            let (mut ok, mut bad) = (0usize, 0usize);
            for (i, f) in files.iter().enumerate() {
                match tonefold_music::analyze_file(f) {
                    Ok(a) => {
                        let v = tonefold_music::corpus::values(&a);
                        writeln!(w, "{},{}", f.file_name().unwrap().to_string_lossy(), v.iter().map(|x| if x.is_finite() { format!("{x:.4}") } else { String::new() }).collect::<Vec<_>>().join(",")).unwrap();
                        ok += 1;
                    }
                    Err(e) => {
                        eprintln!("skip {}: {e}", f.display());
                        bad += 1;
                    }
                }
                if (i + 1) % 250 == 0 {
                    w.flush().unwrap();
                    eprintln!("[{}/{}] ok {ok} bad {bad}", i + 1, files.len());
                }
            }
            eprintln!("done: {ok} tracks, {bad} failed -> {out}");
        }
        Some("ballroom") => {
            let dir = args.next().unwrap_or_else(|| "data/ballroom".into());
            let half = args.next().unwrap_or_else(|| "all".into());
            let idx = std::fs::read_to_string(format!("{dir}/index.csv")).expect("index.csv");
            let (mut n, mut acc1, mut acc2, mut fb, mut fd, mut meter_ok, mut trusted, mut fd_trusted, mut ms) = (0usize, 0usize, 0usize, 0.0, 0.0, 0usize, 0usize, 0.0, 0.0);
            let mut bins = vec![(0usize, 0.0f64); 10];
            let mut ratios: std::collections::BTreeMap<String, usize> = Default::default();
            let mut tbins = vec![(0usize, 0usize, 0usize); 10];
            let mut by_genre: std::collections::BTreeMap<String, (usize, usize, f64)> = Default::default();
            for (i, line) in idx.lines().skip(1).enumerate() {
                if (half == "a" && i % 2 == 1) || (half == "b" && i % 2 == 0) {
                    continue;
                }
                let c: Vec<&str> = line.split(',').collect();
                let (file, genre, bpm, meter) = (c[0], c[1], c[2].parse::<f64>().unwrap(), c[5].parse::<usize>().unwrap());
                let d = tonefold_decode::decode_file(Path::new(&format!("{dir}/audio/{file}"))).expect("decode");
                let t0 = Instant::now();
                let a = tonefold_music::analyze_planes(file.into(), &d.planes, d.rate).expect("analyze");
                ms += t0.elapsed().as_secs_f64() * 1e3;
                let stem = file.trim_end_matches(".wav");
                let (mut rb, mut rd) = (Vec::new(), Vec::new());
                for l in std::fs::read_to_string(format!("{dir}/beats/{stem}.beats")).expect("beats").lines() {
                    let p: Vec<&str> = l.split_whitespace().collect();
                    if p.len() >= 2 {
                        let t: f64 = p[0].parse().unwrap();
                        rb.push(t);
                        if p[1].parse::<f64>().unwrap() as i32 == 1 {
                            rd.push(t);
                        }
                    }
                }
                let g = &a.groove.grid;
                let eb: Vec<f64> = g.beats_s.clone();
                let ed: Vec<f64> = g.downbeat_beats.iter().filter_map(|&k| g.beats_s.get(k).copied()).collect();
                let f_b = metrics::f_measure(&metrics::trim(&rb, 5.0), &metrics::trim(&eb, 5.0), 0.07);
                let f_d = metrics::f_measure(&metrics::trim(&rd, 5.0), &metrics::trim(&ed, 5.0), 0.07);
                let est = a.rhythm.tempo.bpm;
                let (a1, a2) = metrics::tempo_acc(bpm, est);
                if !a1 {
                    let r = est / bpm;
                    let name = [(0.5, "x0.5"), (2.0, "x2"), (1.5, "x1.5"), (2.0 / 3.0, "x0.667"), (3.0, "x3"), (1.0 / 3.0, "x0.333"), (4.0 / 3.0, "x1.333"), (0.75, "x0.75")].iter().find(|(f, _)| (r - f).abs() <= 0.04 * f).map_or("other", |x| x.1);
                    *ratios.entry(name.to_string()).or_default() += 1;
                }
                {
                    let b = ((a.rhythm.tempo.pulse_clarity * 10.0) as usize).min(9);
                    tbins[b].0 += 1;
                    tbins[b].1 += a1 as usize;
                    tbins[b].2 += a2 as usize;
                }
                n += 1;
                acc1 += a1 as usize;
                acc2 += a2 as usize;
                fb += f_b;
                fd += f_d;
                if !g.downbeat_beats.is_empty() {
                    trusted += 1;
                    fd_trusted += f_d;
                    meter_ok += (g.beats_per_bar == meter) as usize;
                    let b = ((g.bar_conf * 10.0) as usize).min(9);
                    bins[b].0 += 1;
                    bins[b].1 += f_d;
                }
                let e = by_genre.entry(genre.to_string()).or_default();
                e.0 += 1;
                e.1 += a2 as usize;
                e.2 += f_d;
            }
            let nf = n as f64;
            println!("ballroom [{half}] n={n}  tempo Acc1 {:.1}%  Acc2 {:.1}%  | beat F {:.3}  | downbeat F {:.3} (all) , bars withheld on {:.0}% , F {:.3} on the {} trusted, meter right {:.0}% of trusted | {:.0} ms/clip",
                100.0 * acc1 as f64 / nf, 100.0 * acc2 as f64 / nf, fb / nf, fd / nf, 100.0 * (n - trusted) as f64 / nf, fd_trusted / trusted.max(1) as f64, trusted, 100.0 * meter_ok as f64 / trusted.max(1) as f64, ms / nf);
            println!("tempo errors (est/ref): {:?}", ratios);
            println!("tempo pulse_clarity bin -> (#tracks, Acc1 %, Acc2 %):");
            for (b, (k, x, y)) in tbins.iter().enumerate() {
                if *k > 0 {
                    println!("  {:.1}-{:.1}: {k:3} tracks, Acc1 {:5.1}  Acc2 {:5.1}", b as f64 / 10.0, (b + 1) as f64 / 10.0, 100.0 * *x as f64 / *k as f64, 100.0 * *y as f64 / *k as f64);
                }
            }
            println!("bar_conf bin -> (#tracks, mean downbeat F):");
            for (b, (k, f)) in bins.iter().enumerate() {
                if *k > 0 {
                    println!("  {:.1}-{:.1}: {k:3} tracks, F {:.3}", b as f64 / 10.0, (b + 1) as f64 / 10.0, f / *k as f64);
                }
            }
            println!("genre: (n, tempo Acc2 %, downbeat F)");
            for (g, (k, a2, f)) in &by_genre {
                println!("  {g:22} {k:3}  {:5.1}  {:.3}", 100.0 * *a2 as f64 / *k as f64, f / *k as f64);
            }
        }
        Some("tempotune") => {
            use tonefold_dsp::rhythm::{onset_envelope, tempo_with, TempoParams};
            let dir = args.next().unwrap_or_else(|| "data/ballroom".into());
            let idx = std::fs::read_to_string(format!("{dir}/index.csv")).expect("index.csv");
            let rows: Vec<(String, f64)> = idx.lines().skip(1).map(|l| { let c: Vec<&str> = l.split(',').collect(); (c[0].to_string(), c[2].parse().unwrap()) }).collect();
            let envs: Vec<(Vec<f32>, f64, f64)> = tonefold_dsp::par::map_chunks(rows.len(), |i| {
                let d = tonefold_decode::decode_file(Path::new(&format!("{dir}/audio/{}", rows[i].0))).expect("decode");
                let b = tonefold_dsp::pyramid::decimate2(&tonefold_dsp::pyramid::mono(&d.planes));
                let m = tonefold_dsp::pyramid::log_mel(&b, d.rate as f64 / 2.0);
                (onset_envelope(&m), m.fps, rows[i].1)
            });
            let score = |p: &TempoParams, half: usize| -> (f64, f64) {
                let (mut a1, mut a2, mut n) = (0, 0, 0);
                for (i, (env, fps, bpm)) in envs.iter().enumerate() {
                    if i % 2 != half { continue; }
                    let (x, y) = metrics::tempo_acc(*bpm, tempo_with(env, *fps, p).bpm);
                    a1 += x as usize; a2 += y as usize; n += 1;
                }
                (100.0 * a1 as f64 / n as f64, 100.0 * a2 as f64 / n as f64)
            };
            let base = TempoParams { mu: 120.0, sigma_oct: 1.0, w_half: 0.0, w_third: 0.0, octave_fix: false };
            println!("baseline (no octave fix): A Acc1/Acc2 {:?}  B {:?}", score(&base, 0), score(&base, 1));
            let mut all = Vec::new();
            for &mu in &[90.0, 100.0, 110.0, 120.0, 130.0, 140.0, 160.0] {
                for &sg in &[0.4, 0.6, 0.8, 1.0, 1.5, 2.5] {
                    for &wh in &[0.0, 0.25, 0.5, 0.75, 1.0] {
                        for &w3 in &[0.0, 0.25, 0.5] {
                            let p = TempoParams { mu, sigma_oct: sg, w_half: wh, w_third: w3, octave_fix: true };
                            all.push((score(&p, 0), p));
                        }
                    }
                }
            }
            all.sort_by(|x, y| y.0 .0.total_cmp(&x.0 .0));
            println!("top 6 on half A (mu, sigma_oct, w_half, w_third) -> A Acc1/Acc2, then the untouched half B:");
            for (sa, p) in all.iter().take(6) {
                println!("  mu {:5.0} sig {:.1} wh {:.2} w3 {:.2} -> A {:.1}/{:.1}   B {:.1}/{:.1}", p.mu, p.sigma_oct, p.w_half, p.w_third, sa.0, sa.1, score(p, 1).0, score(p, 1).1);
            }
        }
        Some("vocal") => {
            use std::io::Write;
            let (dir, out) = (args.next().expect("dir"), args.next().expect("out.csv"));
            let split = std::fs::read_to_string(format!("{dir}/split.csv")).unwrap();
            let mut w = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
            writeln!(w, "split,file,unit,f0,f1,f2,f3,f4,label,pred,{}", (0..40).map(|i| format!("m{i}")).collect::<Vec<_>>().join(",")).unwrap();
            let mut acc: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
            for line in split.lines().skip(1) {
                let c: Vec<&str> = line.split(',').map(|x| x.trim_matches('"')).collect();
                if c.len() < 3 { continue; }
                let (file, lab, sp) = (c[0], c[1], c[2]);
                let Ok(a) = tonefold_music::analyze_file(Path::new(&format!("{dir}/audio/{file}"))) else { eprintln!("skip {file}"); continue };
                let segs: Vec<(f64, f64, bool)> = std::fs::read_to_string(format!("{dir}/labels/{lab}")).unwrap().lines().filter_map(|l| { let p: Vec<&str> = l.split_whitespace().collect(); (p.len() >= 3).then(|| (p[0].parse().unwrap(), p[1].parse().unwrap(), p[2] == "sing")) }).collect();
                let v = &a.structure.vocal;
                let t = &a.structure.grid.t;
                for u in 0..v.features.len().min(t.len().saturating_sub(1)) {
                    let (t0, t1) = (t[u], t[u + 1]);
                    let sing: f64 = segs.iter().filter(|s| s.2).map(|s| (s.1.min(t1) - s.0.max(t0)).max(0.0)).sum();
                    let label = (sing / (t1 - t0).max(1e-9) > 0.5) as u8;
                    let pred = (v.likelihood[u] > 0.5) as u8;
                    let f = v.features[u];
                    writeln!(w, "{sp},\"{file}\",{u},{},{},{},{},{},{label},{pred},{}", f[0], f[1], f[2], f[3], f[4], v.cepstral[u].iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).unwrap();
                    let e = acc.entry(sp.to_string()).or_default();
                    e.0 += (label == pred) as usize;
                    e.1 += 1;
                }
            }
            for (sp, (ok, n)) in &acc {
                println!("current model on {sp}: {:.1}% of {n} units", 100.0 * *ok as f64 / *n as f64);
            }
        }
        Some("rhythm") => {
            for f in args {
                let d = tonefold_decode::decode_file_parallel(Path::new(&f)).expect("decode");
                let t0 = Instant::now();
                let mono = tonefold_dsp::pyramid::mono(&d.planes);
                let b = tonefold_dsp::pyramid::decimate2(&mono);
                let t1 = Instant::now();
                let lm = tonefold_dsp::pyramid::log_mel(&b, d.rate as f64 / 2.0);
                let t2 = Instant::now();
                let r = tonefold_dsp::rhythm::analyze(&lm);
                let t3 = Instant::now();
                let means: Vec<String> = (0..lm.n_mels).map(|m| format!("{:.4}", (0..lm.frames()).map(|t| lm.row(t)[m] as f64).sum::<f64>() / lm.frames() as f64)).collect();
                println!("{f}\t{:.2}\t{:?}\t{:.2}\t{}\t{:.2}\t{:.1}/{:.1}/{:.1}\t{}", r.tempo.bpm, r.tempo.alternates.iter().map(|a| format!("{:.1}@{:.2}", a.0, a.1)).collect::<Vec<_>>(), r.beat_bpm, r.beats.len(), r.tempo.pulse_clarity,
                    (t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3, (t3 - t2).as_secs_f64() * 1e3, means.join(","));
            }
        }
        Some("secparity") => {
            let (wp, mp, rp) = (args.next().expect("net"), args.next().expect("mel"), args.next().expect("ref"));
            let net = tonefold_beat::BeatNet::from_bytes(&std::fs::read(&wp).expect("weights")).expect("parse tfs1");
            let raw = std::fs::read(&mp).expect("mel");
            let frames = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
            let mel: Vec<f32> = raw[4..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let reference: Vec<f32> = std::fs::read(&rp).expect("ref").chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let got = net.forward(&mel, frames);
            let n = got.beat.len().min(reference.len());
            let worst = (0..n).map(|i| (got.beat[i] - reference[i]).abs()).fold(0f32, f32::max);
            println!("frames {frames} (compared {n})  params {}  max abs diff {worst:.3e}  downbeat head empty: {}", net.params(), got.downbeat.is_empty());
        }
        Some("beatdump") => {
            let f = args.next().expect("audio");
            let a = tonefold_music::analyze_file(Path::new(&f)).expect("analyze");
            let g = &a.groove.grid;
            let gaps: Vec<usize> = g.downbeat_beats.windows(2).map(|w| w[1] - w[0]).collect();
            let first = g.downbeat_beats.first().map(|&i| g.beats_s[i]).unwrap_or(f64::NAN);
            println!("{} beats, {} downbeats, {}/4 (conf {:.2}, {}), first downbeat {:.1}s, gaps {:?}", g.beats_s.len(), g.downbeat_beats.len(), g.beats_per_bar, g.bar_conf, g.source, first, gaps);
        }
        Some("secmel") => {
            use std::io::Write;
            let (f, out) = (args.next().expect("audio"), args.next().expect("out.bin"));
            let pool: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(4);
            let d = tonefold_decode::decode_file_parallel(Path::new(&f)).expect("decode");
            let mono_b = tonefold_dsp::pyramid::decimate2(&tonefold_dsp::pyramid::mono(&d.planes));
            let lm = tonefold_dsp::pyramid::log_mel_beat_this(&mono_b, d.rate as f64 / 2.0);
            let (nf, bins) = (lm.frames(), lm.data.len() / lm.frames().max(1));
            let out_f = nf / pool;
            let mut w = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
            w.write_all(&(out_f as u32).to_le_bytes()).unwrap();
            w.write_all(&(bins as u32).to_le_bytes()).unwrap();
            for t in 0..out_f {
                for b in 0..bins {
                    let m = (0..pool).map(|k| lm.data[(t * pool + k) * bins + b]).fold(f32::NEG_INFINITY, f32::max);
                    w.write_all(&m.to_le_bytes()).unwrap();
                }
            }
            eprintln!("{out}: {out_f} frames x {bins} bins at {:.3} fps", lm.fps / pool as f64);
        }
        Some("melbin") => {
            use std::io::Write;
            let (f, out) = (args.next().expect("audio"), args.next().expect("out"));
            let d = tonefold_decode::decode_file_parallel(Path::new(&f)).expect("decode");
            let mono_b = tonefold_dsp::pyramid::decimate2(&tonefold_dsp::pyramid::mono(&d.planes));
            let lm = tonefold_dsp::pyramid::log_mel_beat_this(&mono_b, d.rate as f64 / 2.0);
            let mut w = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
            w.write_all(&(lm.frames() as u32).to_le_bytes()).unwrap();
            for v in &lm.data {
                w.write_all(&v.to_le_bytes()).unwrap();
            }
            if let Some(m) = args.next() {
                let mut w = std::io::BufWriter::new(std::fs::File::create(m).unwrap());
                for v in &mono_b {
                    w.write_all(&v.to_le_bytes()).unwrap();
                }
            }
            eprintln!("{} frames at {:.2} fps, rate {} -> {}", lm.frames(), lm.fps, d.rate, d.rate / 2);
        }
        Some("beatcheck") => {
            let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect() };
            let net = tonefold_beat::BeatNet::from_bytes(&std::fs::read(args.next().expect("tfw")).unwrap()).expect("load");
            let raw = std::fs::read(args.next().expect("mel")).unwrap();
            let t = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
            let want = f32s(&std::fs::read(args.next().expect("ref")).unwrap());
            let got = net.forward(&f32s(&raw[4..]), t);
            let worst = (0..t).map(|i| (got.beat[i] - want[2 * i]).abs().max((got.downbeat[i] - want[2 * i + 1]).abs())).fold(0f32, f32::max);
            let (b, d) = tonefold_beat::pick(&got, 50.0);
            println!("{t} frames: max |rust - pytorch| = {worst:.3e}; picked {} beats, {} downbeats", b.len(), d.len());
        }
        Some("beatbench") => {
            let net = tonefold_beat::BeatNet::from_bytes(&std::fs::read(args.next().expect("tfw")).unwrap()).expect("load");
            let raw = std::fs::read(args.next().expect("mel")).unwrap();
            let f: Vec<f32> = raw[4..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
            let t = 7500;
            let mel: Vec<f32> = (0..t * 128).map(|i| f[i % f.len()]).collect();
            let mut best = f64::MAX;
            for _ in 0..7 {
                let t0 = Instant::now();
                std::hint::black_box(net.forward_track(&mel, t));
                best = best.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!("beat net: {} params, {t} frames (150 s), chunked whole-track: {best:.1} ms best of 7", net.params());
        }
        Some("fftbench") => {
            use rustfft::{num_complex::Complex, FftPlanner};
            for n in [512usize, 1024, 2048, 4096] {
                let x: Vec<f32> = (0..n).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
                let reps = 20_000_000 / n;
                let f = tonefold_fft::RealFft::new(n);
                let (mut sc, mut out) = (vec![0f32; f.scratch_len()], vec![[0f32; 2]; f.out_len()]);
                let t = Instant::now();
                for _ in 0..reps {
                    f.forward(std::hint::black_box(&x), &mut sc, &mut out);
                    std::hint::black_box(&out);
                }
                let ours = t.elapsed().as_secs_f64() * 1e9 / reps as f64;
                let plan = FftPlanner::<f32>::new().plan_fft_forward(n);
                let mut buf: Vec<Complex<f32>> = vec![Complex::new(0.0, 0.0); n];
                let mut scratch = vec![Complex::new(0.0, 0.0); plan.get_inplace_scratch_len()];
                let t = Instant::now();
                for _ in 0..reps {
                    for (b, v) in buf.iter_mut().zip(&x) {
                        *b = Complex::new(*v, 0.0);
                    }
                    plan.process_with_scratch(&mut buf, &mut scratch);
                    std::hint::black_box(&buf);
                }
                let theirs = t.elapsed().as_secs_f64() * 1e9 / reps as f64;
                println!("n={n}: tonefold {ours:.0} ns   rustfft (complex, real input) {theirs:.0} ns   ratio {:.2}x", theirs / ours);
            }
        }
        Some("pdecode") => {
            for f in args {
                let t = Instant::now();
                let a = tonefold_decode::decode_file(Path::new(&f)).expect("serial");
                let serial = t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                let b = tonefold_decode::decode_file_parallel(Path::new(&f)).expect("parallel");
                let par = t.elapsed().as_secs_f64() * 1e3;
                let n = a.frames().min(b.frames());
                let same = a.planes.iter().zip(&b.planes).all(|(x, y)| x[..n].iter().zip(&y[..n]).all(|(p, q)| p.to_bits() == q.to_bits()));
                println!("{f}\tserial {serial:.0} ms\tparallel {par:.0} ms\tframes {} vs {}\tbit-identical over common part: {same}", a.frames(), b.frames());
            }
        }
        Some("measure") => {
            for f in args {
                let d = tonefold_decode::decode_file(Path::new(&f)).expect("decode");
                let t = Instant::now();
                let m = tonefold_dsp::measure(&d.planes, d.rate, false);
                let fast = t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                let x = tonefold_dsp::measure(&d.planes, d.rate, true);
                let exact = t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                let tn = tonefold_dsp::tonal::analyze(&d.planes, d.rate);
                let tonal_ms = t.elapsed().as_secs_f64() * 1e3;
                let plat: Vec<String> = tonefold_dsp::platform::PLATFORMS.iter().map(|p| format!("{} {:+.1}{}", p.name, tonefold_dsp::platform::playback(p, m.integrated_lufs, m.true_peak_dbtp).gain_db, if tonefold_dsp::platform::playback(p, m.integrated_lufs, m.true_peak_dbtp).headroom_limited { "*" } else { "" })).collect();
                println!("  tonal {:.0} ms: sub/low/lowmid/pres/air {:.1}/{:.1}/{:.1}/{:.1}/{:.1} dB  tilt {:.1} dB/oct  bright {:.0} Hz (iqr {:.0})  noisy {:.2}  sharp {:.2}  frames {}/{}\n  playback dB: {}",
                    tonal_ms, tn.bands_db[0], tn.bands_db[1], tn.bands_db[2], tn.bands_db[3], tn.bands_db[4], tn.tilt_db_oct, tn.brightness_hz, tn.brightness_iqr_hz, tn.noisiness, tn.sharpness, tn.frames_used, tn.frames_total, plat.join(", "));
                println!("{f}\n  {:.1}s  I {:.1} LUFS  LRA {:.1}  TP {:.2} (exact {:.2})  PLR {:.1}  PSR med {:.1} min {:.1}  mono {:+.2} LU  corr {:.2}  overs {}  clip {}  | fast {:.0} ms, exact-TP {:.0} ms",
                    m.seconds, m.integrated_lufs, m.lra_lu, m.true_peak_dbtp, x.true_peak_dbtp, m.plr_db, m.psr_median_db, m.psr_min_db, m.mono_loss_lu,
                    m.stereo.map_or(f64::NAN, |s| s.correlation), m.clip.overs, m.clip.clipped, fast, exact);
            }
        }
        Some("pcm") => {
            use std::io::Write;
            let d = tonefold_decode::decode_file(Path::new(&args.next().expect("file"))).expect("decode");
            let mut out = std::io::BufWriter::new(std::io::stdout().lock());
            for i in 0..d.frames() {
                for p in &d.planes {
                    out.write_all(&p[i].to_le_bytes()).unwrap();
                }
            }
        }
        _ => eprintln!("usage: tonefold-eval decode|pcm <files…>"),
    }
}
