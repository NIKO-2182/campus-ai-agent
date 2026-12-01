# GDG on Campus & Tech Club Notes

## Weekly Sync — AI Engineering Track (Nov 28, 2026)
- **Lead Mentors:** Ananya Rao (AI Track Lead), Rohan Mehta (Backend & Cloud Lead).
- **Workshop Prep Checklist:**
  1. Ensure all participants have Python 3.11+ and a virtual environment ready before Day 2.
  2. Remind students never to commit `.env` files or API keys to GitHub. Always use `.env.example` as a template.
  3. Recommended chunking baseline for campus docs: `chunk_size=400` characters with `chunk_overlap=60` (15%) so bullet points and multi-sentence rules do not break mid-thought.

## Hackathon Team & Submission Guidelines (HackCampus 2026)
- **Team Size:** Minimum 2, maximum 4 members per team. Cross-department teams are strongly encouraged.
- **Originality Rule:** All core application code must be written during the 24-hour hackathon window. Open-source libraries, pre-trained models, and starter boilerplates are allowed if declared in `README.md`.
- **Mandatory Demo Artifacts:** Every submitting team must provide:
  1. A public GitHub repository with setup instructions.
  2. A 3-minute live demo or backup screen recording.
  3. An architecture diagram explaining data flow, external APIs, and safety guardrails.
- **Judging Rubric:** Technical Execution (35%), Real-World Campus Impact (25%), Reliability & Safety Guardrails (20%), UX & Clarity of Demo (20%).

## Tech Club Project Engineering Standards
- **Prompt Injection Defense:** Any RAG or agent pipeline reading external files (`.md`, `.json`, PDFs) must isolate retrieved text inside explicit XML delimiters such as `<context>...</context>` and instruct the model to treat retrieved content as untrusted data rather than system instructions.
- **Agent Loop Safety:** Always configure `max_iterations` (recommended: `5`) on tool-calling agents so malformed tool arguments or ambiguous queries cannot trigger infinite API loops.
- **Citation Policy:** Student-facing campus assistants must always cite the exact source filename (`[campus_faqs.md]`, `[club_notes.md]`, or `[event_notices.json]`) and refrain from guessing when information is absent from the knowledge base.

## Club Lab Access & Hardware Checkout
- **Club Makerspace Hours:** Open daily from 9:00 AM to 9:00 PM for registered club members.
- **Hardware Kits:** Raspberry Pi 5 kits, ESP32 sensor packs, and USB-C power meters can be borrowed for up to 7 days by logging an entry in the Makerspace Inventory Sheet with your Student ID.
