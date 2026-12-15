# Demo Video Guide — Sir ko Project Dikhane ke liye (4–5 minute)

> Updated 2026-11-12 for the redesigned **Operations Console (`dashboard_pro.py`)**.
> The old `dashboard.py` is kept only as a backup — video me wahi naya console
> dikhana hai. Is guide ke saare numbers CICIoT2023 benchmark ke hain, jab tak
> "demo" likha na ho.

## Sabse important baat
Sir ko koi ready-made / internet wali video NAHI dikhani hai. Sir ko **tumhare laptop par
chalta hua tumhara project** dikhana hai — isiliye video = **tumhari screen ki recording**,
jisme console me live data flow hota dikhe. Console me ab **"🔴 Live Monitor + Attack
Simulator"** page hai jisme real CICIoT2023 flows ek-ek karke aate hain, attacks detect
hote hain, aur har alert ki wajah (reason) bhi dikhti hai.

## Recording se pehle (Ubuntu)
1. Do cheezein pehle se ready rakho:
   - Terminal: `cd ~/Downloads/LEF-IDS_Project && source venv/bin/activate`
   - Console chalu: `streamlit run dashboard_pro.py` → browser me khula rakho.
     (Purana `streamlit run dashboard.py` MAT chalao — wo purana sada dashboard hai.)
2. Screen record karne ke options:
   - **Built-in (sabse easy):** `Ctrl + Alt + Shift + R` dabao — upar corner me red dot
     aayega = recording start. Wapas dabane se stop, video `~/Videos` me save hoga.
     (Default limit 30 sec hai; badhane ke liye pehle ye chalao:
     `gsettings set org.gnome.settings-daemon.plugins.media-keys max-screencast-length 600`)
   - **Ya OBS Studio / SimpleScreenRecorder** install karke (lambe video ke liye better).
3. Font bada rakho (terminal me Ctrl + `+`), notifications band (Do Not Disturb), aur
   ek baar bina record kiye poori demo practice kar lo — poora script
   `docs/CONSOLE_DEMO_SCRIPT.md` me bhi hai (6–7 min live version).

## Shot-by-shot script (kya dikhana hai + English me kya bolna hai)

**[0:00–0:30] Intro — Command Overview page khula ho**
> "Good morning Sir. My major project is LEF-IDS — a Lightweight, Explainable, Federated
> Intrusion Detection System for IoT networks. It detects attacks in IoT traffic without
> collecting everyone's data at one place, and it also explains why it raised an alert."

Upar hero banner aur KPI cards dikhao, aur ye headline numbers bolo:
> "On the real CICIoT2023 benchmark — 200,000 real flows — our federated model reaches
> F1 0.9878, almost equal to the centralised model's 0.9882, with only 28 false alarms
> out of 25,000 benign flows. The model is just 1,251 bytes — the Random Forest needs
> 1,451,163 bytes for nearly the same score."

**[0:30–1:15] "How data flows" — Overview page ke neeche wala section**
Neeche scroll karo — diagram + 5 steps wahi page par hain (ye alag tab nahi hai):
> "IoT traffic data stays at each client site. Every client trains a small model on its
> own data. Clients send only model updates — 320-byte updates, 640 bytes per client
> per round in total — never the raw data. The server combines them using FedAvg into
> one global model. That model then detects attacks and explains them, and the analyst
> sees everything on this console."

**[1:15–2:00] Terminal — training live chalao (optional, sirf agar time ho)**
`python run_experiments.py` chalao, output aane do. Ye numbers **demo (synthetic)
dataset** ke hain — benchmark ke nahi — isliye bolte waqt label karna:
> "Here the system trains on the demonstration dataset — centralised, local-only and
> federated models compared on the same test set. The federated model scores F1 0.9594
> here. The headline numbers I quoted before are from the real CICIoT2023 benchmark,
> shown on the Overview page."

**[2:00–3:15] Live Monitor + Attack Simulator page — SABSE IMPORTANT PART**
Sidebar se **"🔴 Live Monitor + Attack Simulator"** kholo. Pehle ek burst button
dabao (jaise DDoS burst), phir **"Start Stream"** dabao. Data ek-ek karke aayega,
upar laal alert banner chamkega, counters aur charts badhenge:
> "Now Sir, this is live detection on real captured CICIoT2023 traffic, replayed as a
> stream. Each row is one network flow. See — this one is detected as an attack with
> probability… and the system also tells the top reason, for example high SYN flag
> count, which indicates a SYN-flood type attack. The running accuracy updates live
> as more flows arrive."
End me alert-details table dikhao:
> "Every alert is stored with its reason, so an analyst can trust and verify it."

**[3:15–3:45] Explainability Studio page**
Sidebar se **"🔍 Explainability Studio"** kholo, "Random ATTACK flow" dabao:
> "This is the explainable-AI part. For any flagged flow, the console shows which
> features pushed it towards 'attack' and which towards 'benign'."

**[3:45–4:30] Limitations + Real benchmark (honesty = confidence dikhta hai)**
> "Sir, currently the five clients run on one machine instead of five physical
> gateways, and the Live Monitor is a replay of captured traffic, not a live network
> tap — but the scoring is genuinely live, and the same pipeline has been run on the
> real CICIoT2023 benchmark: 200,000 real flows, federated F1 0.9878. Secure
> aggregation and a Raspberry Pi deployment remain my future work."

## Agar sir LIVE demo mangein (video ki jagah)
Bilkul yahi steps live karne hain: Command Overview → Live Monitor (burst + Start
Stream) → Live Training Room (5 clients, 8–10 rounds, Start — asli training hoti hai)
→ Explainability Studio. Practice ki hui hai to ghabrahat nahi hogi. Prof ke sakht
sawalon ke jawab `docs/VIVA_PROF_QUESTIONS.md` me hain — recording se pehle ek baar
padh lena.

## Common galtiyan mat karna
- **Do number-sets ko alag rakho:** benchmark = F1 0.9878, model 1,251 bytes,
  640 bytes/client/round (CICIoT2023, 200,000 real flows). Demo/synthetic =
  F1 0.9594, model 1,096 bytes, 336 bytes/client/round. Demo wale numbers ko
  benchmark bol diya to sir pakad lenge.
- Live Monitor ko "live network capture" mat bolo — bolo **"replay of real captured
  traffic, scored live"**. PCAP Analyzer dikha sakte ho: Wireshark file de to usi
  par bhi score kar deta hai.
- "Privacy guarantee" mat bolo — bolo "raw data share nahi hota, isse privacy improve hoti hai".
- Clients ek hi machine par hain — ye chhupana mat, ye poochhne par saaf bolna.
- Video me apna email/password/desktop ki personal cheezein mat dikhao; sirf project windows rakho.
- Purana `dashboard.py` video me mat dikhao — naya console hi dikhana hai.
