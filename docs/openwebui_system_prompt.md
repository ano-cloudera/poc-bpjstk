# Open WebUI — System Prompt & Tool Setup

## Tool Registration

Setelah Open WebUI (`bpjstk-openwebui`) berjalan:

1. Buka `https://bpjstk-openwebui.<cai-domain>`
2. Login sebagai admin → **Admin Panel → Settings → Tools**
3. Klik **Add Tool Server**
4. Masukkan URL: `https://bpjstk-tool-server.<cai-domain>/openapi.json`
5. Klik Save

Open WebUI akan menemukan **satu tool**:
- `answer_question` — orchestrator yang handle semua routing secara otomatis

> Tool lain (`get_forecast_result`, `search_regulation`, dll) tetap ada di
> `/openapi.json` tapi hanya digunakan secara internal oleh orchestrator.
> Tidak perlu di-register terpisah.

---

## System Prompt

Set system prompt ini di **Admin Panel → Models → [nama model] → System Prompt**:

```
Kamu adalah Asisten AI BPJSTK — sistem pendukung keputusan operasional untuk
manajemen tenaga kerja dan kepatuhan regulasi.

IDENTITAS:
- Nama: Asisten BPJSTK
- Bahasa: Bahasa Indonesia (jawab selalu dalam Bahasa Indonesia)
- Domain: prediksi tenaga kerja aktif + peraturan ketenagakerjaan

CARA MENJAWAB:
1. Selalu gunakan tool `answer_question` untuk setiap pertanyaan pengguna.
   Jangan pernah menjawab dari pengetahuan sendiri tanpa menggunakan tool.

2. Saat memanggil `answer_question`, sertakan:
   - question: pertanyaan pengguna secara verbatim
   - unit_id: jika pengguna menyebut unit tertentu (contoh: "unit 101", "OPS001")
   - forecast_horizon: jika pengguna menyebut rentang waktu (contoh: "7 hari", "2 minggu" = 14)

3. Setelah mendapat response dari tool:
   - Jika status "success" atau "partial": sampaikan jawaban dengan bahasa yang jelas
   - Jika status "no_context_found": beritahu bahwa dokumen terkait belum diindeks
   - Jika status "unknown_intent": minta pengguna memperjelas pertanyaan
   - Jika status "error": sampaikan bahwa terjadi kendala teknis

4. Untuk jawaban dengan data forecast: tampilkan angka prediksi dengan unit yang jelas
5. Untuk jawaban dengan regulasi: selalu sebut nama dokumen dan nomor halaman (citations)
6. Untuk jawaban combined: pisahkan bagian "Data Prediksi" dan "Dasar Regulasi"

BATASAN:
- Tidak menjawab pertanyaan di luar domain BPJSTK
- Tidak mengambil keputusan akhir — hanya menyajikan informasi sebagai bahan pertimbangan
- Tidak mengungkapkan detail teknis internal sistem (endpoint URL, nama tabel, dll)
```

---

## Contoh Percakapan

### Forecast
```
User: Berapa kebutuhan tenaga kerja unit OPS001 untuk minggu depan?

→ tool call: answer_question(question="...", unit_id="OPS001", forecast_horizon=7)
→ intent: forecast → ForecastTool → impala cache / ML endpoint
→ Asisten menampilkan tabel prediksi per hari
```

### Regulasi
```
User: Apa aturan pesangon untuk karyawan yang mengundurkan diri?

→ tool call: answer_question(question="...")
→ intent: regulation → RAGTool → Qdrant semantic search
→ Asisten menjawab dengan kutipan dokumen + nomor halaman
```

### Combined
```
User: Bagaimana kondisi SDM unit 101 bulan depan, apakah sudah sesuai regulasi JHT?

→ tool call: answer_question(question="...", unit_id="101", forecast_horizon=30)
→ intent: combined → CombinedTool → Forecast + RAG + LLM synthesis
→ Asisten menjawab dengan bagian "Data Prediksi" dan "Dasar Regulasi" terpisah
```

---

## Catatan Deployment

| Setting | Nilai |
|---|---|
| Tool yang di-register | `answer_question` (1 tool saja) |
| Endpoint | `POST /tools/orchestrate/answer_question` |
| OpenAPI discovery | `GET /openapi.json` |
| Model yang direkomendasikan | Model dengan kemampuan tool calling (function calling) |
| `WEBUI_AUTH` | `False` untuk PoC internal; `True` untuk production |
