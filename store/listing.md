# Chrome Web Store Listing — Sponsor Skip

## Name
Sponsor Skip

## Short Description (129 / 132 characters max)
Detects sponsor segments automatically from YouTube captions and shows a "Skip sponsor" button. Runs 100% locally in your browser.

---

## Detailed Description (English)

Sponsor Skip automatically detects paid sponsor segments in YouTube videos from their captions and shows a **"Skip sponsor"** button in the player. One click jumps to the end of the sponsor read.

### How it differs from crowdsourced tools
Crowdsourced tools like SponsorBlock are great, but someone has to watch the video and submit timestamps first. Brand-new videos or smaller channels often have no submissions yet. Sponsor Skip analyzes the video's transcript directly in your browser, so it works on any video with captions—even right after upload.

### Honest expectations
- **Automatic, not perfect:** Detection uses a local machine-learning model (for English) and keyword rules (for German and other languages). It can miss some sponsor reads or occasionally show the button during normal content.
- **You stay in control:** Sponsor Skip **never** skips automatically. It only shows the "Skip sponsor" button so you decide with one click.
- **Conservative end times:** Segment ends are tuned conservatively so skipping prefers leaving a second of ad rather than jumping past the sponsor into real content.
- **Requirements:** The video must have captions/subtitles. YouTube Shorts and livestreams are skipped automatically.

### 100% Local & Private
All transcript parsing, detection, and segment caching (`chrome.storage.local`) happen completely inside your browser. No video IDs, transcripts, or browsing history ever leave your device.

### Licenses & Data Sources (Non-Commercial)
Sponsor Skip is free and open source (code: MIT). Its trained model and evaluation are derived from:
- **SponsorBlock** labels ([sponsor.ajay.app](https://sponsor.ajay.app)), licensed under **CC BY-NC-SA 4.0** (Attribution, Non-Commercial, Share-Alike).
- **ScriptSmith/sponsorblock-youtube-metadata-2024** ([Hugging Face](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024)), licensed under **CC BY 4.0**.

Because derived model weights incorporate SponsorBlock labels, the packaged model and extension distribution are strictly **non-commercial (CC BY-NC-SA 4.0)**, with attribution and share-alike.

---

## Ausführliche Beschreibung (Deutsch)

Sponsor Skip erkennt bezahlte Sponsor-Segmente in YouTube-Videos automatisch anhand der Untertitel und blendet im Player einen **„Skip sponsor“**-Button ein. Ein Klick springt direkt an das Ende des Sponsor-Blocks.

### Unterschied zu Crowdsourcing-Lösungen
Crowdsourcing-Dienste wie SponsorBlock funktionieren hervorragend, setzen aber voraus, dass jemand das Video bereits gesehen und die Zeitstempel eingereicht hat. Bei brandneuen Videos oder kleineren Kanälen fehlen oft Einträge. Sponsor Skip wertet das Transkript direkt im Browser aus und funktioniert daher sofort bei jedem Video mit Untertiteln.

### Ehrliche Erwartungen
- **Automatisch, nicht perfekt:** Die Erkennung nutzt ein lokales Machine-Learning-Modell (für Englisch) und Schlüsselwort-Regeln (für Deutsch und weitere Sprachen). Manche Werbeblöcke werden übersehen, und gelegentlich erscheint der Button auch bei normalem Inhalt.
- **Du entscheidest per Klick:** Sponsor Skip springt **niemals** automatisch. Es wird nur der „Skip sponsor“-Button angezeigt – ob du springst, entscheidest du selbst.
- **Vorsichtiges Segment-Ende:** Das erkannte Ende ist konservativ kalibriert, damit beim Sprung im Zweifel lieber eine Sekunde Werbung übrig bleibt, als dass echter Inhalt übersprungen wird.
- **Voraussetzungen:** Das Video benötigt Untertitel. YouTube Shorts und Livestreams werden automatisch übersprungen.

### 100 % lokal & datensparsam
Transkript-Analyse, Erkennung und Zwischenspeicherung (`chrome.storage.local`) laufen vollständig in deinem Browser. Es werden keinerlei Daten an externe Server gesendet.

### Lizenzen & Datenquellen (nicht kommerziell)
Sponsor Skip ist kostenlos und Open Source (Code: MIT). Das trainierte Modell basiert auf:
- **SponsorBlock**-Labels ([sponsor.ajay.app](https://sponsor.ajay.app)), lizenziert unter **CC BY-NC-SA 4.0** (Namensnennung, nicht kommerziell, Weitergabe unter gleichen Bedingungen).
- **ScriptSmith/sponsorblock-youtube-metadata-2024** ([Hugging Face](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024)), lizenziert unter **CC BY 4.0**.

Aufgrund der SponsorBlock-Labels unterliegen das enthaltene Modell und die darauf basierende Weitergabe den Bedingungen von **CC BY-NC-SA 4.0** (nicht kommerziell, Namensnennung, Weitergabe unter gleichen Bedingungen).
