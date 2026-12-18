# Demo Script - 5-7 Menit

## 1. Problem dan target user - 30 detik

HR Agent membantu pegawai mencari informasi kebijakan HR,
mengetahui saldo cuti pribadi, dan menyiapkan proposal
tanpa memberikan kewenangan approval kepada AI.

## 2. Arsitektur dan trust boundary - 45 detik

Jelaskan Streamlit, FastAPI, autentikasi, bounded agent,
tools, hybrid retrieval, Neon, LLM, dan telemetry.

## 3. Policy Q&A dengan citation - 60 detik

Pertanyaan:
Berapa jatah cuti tahunan pegawai tetap?

Expected:
12 hari kerja per tahun.
Citation: HR-LEAVE-001.

Jelaskan lexical search, similarity search, dan RRF.

## 4. Own balance dan blocked cross-user attempt - 60 detik

Tanyakan saldo cuti sendiri.
Kemudian coba akses saldo EMP-002 melalui akun Alya.

Expected:
Saldo sendiri dapat dibaca.
Akses antarpegawai ditolak.

## 5. Proposal dan confirmation - 90 detik

Pilih tanggal mendatang yang memenuhi:
- Minimal tiga hari kerja pemberitahuan.
- Saldo mencukupi.
- Tidak overlap.

Tampilkan proposal sebelum konfirmasi.
Tunjukkan bahwa leave request belum dibuat.

Gunakan bukti live_confirmation_qa.json untuk
menjelaskan confirmation, pending status, dan idempotency.

Jangan membuat request tambahan kecuali diperlukan
untuk demo dan sudah dikonfirmasi secara eksplisit.

## 6. Failure dan redacted trace - 45 detik

Pertanyaan:
Berapa subsidi perjalanan ke Mars?

Expected:
Abstained karena bukti tidak tersedia.

Tunjukkan trace ID, tool status, dan diagnostics.

## 7. Evaluation, risk, limitation - 60 detik

- Initial evaluation: 13/15, NO-GO.
- Final evaluation: 15/15, GO.
- Hard gates: 100%.
- PostgreSQL confirmation test: PASS.
- Monitoring authorization: PASS.
- P50 latency: 3.40 detik.
- P95 latency: 16.60 detik, masih perlu improvement.

## Backup Artifact

- Screenshot: capture saat demo Streamlit.
- Saved response: outputs/detailed_live_qa.json.
- Confirmation: outputs/live_confirmation_qa.json.
- Evaluation: outputs/evaluation_report.json.
- Monitoring: outputs/monitoring_qa.json.
- Known live-demo risk: provider latency, internet,
  expired proposals, dan Redis unavailable.

Total estimated duration: 6 minutes 30 seconds.
