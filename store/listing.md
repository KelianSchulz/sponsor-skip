# Chrome Web Store Listing — Sponsor Skip (v1.0.0)

## Name
Sponsor Skip

## Short Description (129 / 132 characters max)
Detects sponsor segments automatically from YouTube captions and shows a "Skip sponsor" button. Runs 100% locally in your browser.

---

## Detailed Description (English)

Sponsor Skip automatically detects paid sponsor segments in YouTube videos from their captions and shows a **"Skip sponsor · XX s"** button in the player. One click jumps to the end of the sponsor read.

### How it differs from crowdsourced tools
Crowdsourced tools like SponsorBlock are great, but someone has to watch the video and submit timestamps first. Brand-new uploads or smaller channels often have no submissions yet. Sponsor Skip analyzes the video's captions directly in your browser, so it works on any video with captions—even right after upload.

### Honest expectations & supported languages
- **You stay in control:** Sponsor Skip **never** skips automatically. It only shows the **"Skip sponsor · XX s"** button when the local detector is confident it found a sponsor read (or an explicit sponsor chapter)—one click jumps to the end.
- **Conservative end times:** Segment ends are tuned conservatively so skipping prefers leaving a second of ad rather than jumping past the sponsor into real video content.
- **Supported languages:** Full local machine-learning + sequence-model support for **English** and **German**; limited rule-based keyword and sponsor-chapter support for **other languages**.
- **Requirements & limitations:** The video must have captions/subtitles. YouTube Shorts and livestreams are skipped automatically. Because detection is conservative, some quieter or native-sounding sponsor reads can be missed, and seamless ad-to-topic transitions can occasionally jump too far.

### 100% Local & Private
All caption parsing, detection, and caching happen completely inside your Chrome browser—no external servers, no accounts, no tracking. Only your on/off toggle and detected `{start, end}` timestamps for up to 200 recent videos are stored locally in `chrome.storage.local` (raw transcripts are never saved). No video IDs, captions, or browsing history ever leave your device.  
Privacy Policy: https://kelianschulz.github.io/sponsor-skip/privacy-policy.html

### Licenses & Data Sources (Non-Commercial)
Sponsor Skip is free and open source (code: MIT). Its bundled models and evaluation are derived from:
- **SponsorBlock** labels ([sponsor.ajay.app](https://sponsor.ajay.app)), licensed under **CC BY-NC-SA 4.0** (Attribution, Non-Commercial, Share-Alike).
- **ScriptSmith/sponsorblock-youtube-metadata-2024** ([Hugging Face](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024)), licensed under **CC BY 4.0** (Attribution).

Because derived model weights incorporate SponsorBlock labels, the packaged models and extension distribution are strictly **non-commercial (CC BY-NC-SA 4.0)**, with attribution and share-alike.

---

## Ausführliche Beschreibung (Deutsch)

Sponsor Skip erkennt bezahlte Sponsor-Segmente in YouTube-Videos automatisch anhand der Untertitel und blendet im Player einen **„Skip sponsor · XX s“**-Button ein. Ein Klick springt direkt an das Ende des Sponsor-Blocks.

### Unterschied zu Crowdsourcing-Lösungen
Crowdsourcing-Dienste wie SponsorBlock funktionieren hervorragend, setzen aber voraus, dass jemand das Video bereits gesehen und die Zeitstempel eingereicht hat. Bei brandneuen Videos oder kleineren Kanälen fehlen oft Einträge. Sponsor Skip wertet die Untertitel direkt im Browser aus und funktioniert daher sofort bei jedem Video mit Untertiteln.

### Ehrliche Erwartungen & unterstützte Sprachen
- **Du entscheidest per Klick:** Sponsor Skip springt **niemals** automatisch. Der **„Skip sponsor · XX s“**-Button erscheint nur, wenn sich das lokale Modell sicher ist (oder ein eindeutiges Sponsor-Kapitel vorliegt) – ein Klick springt ans Segment-Ende.
- **Vorsichtiges Segment-Ende:** Das erkannte Ende ist konservativ kalibriert, damit beim Sprung im Zweifel lieber eine Sekunde Werbung übrig bleibt, als dass echter Inhalt übersprungen wird.
- **Unterstützte Sprachen:** Volle Unterstützung über lokale Machine-Learning-Modelle mit Sequenzdekodierung für **Englisch** und **Deutsch**; eingeschränkte regelbasierte Erkennung (Schlüsselwörter & Sponsor-Kapitel) für **weitere Sprachen**.
- **Voraussetzungen & Grenzen:** Das Video benötigt Untertitel. YouTube Shorts und Livestreams werden automatisch übersprungen. Durch die vorsichtige Erkennung werden manche ruhigen oder nahtlos eingebundenen Sponsoren übersehen, und bei Übergängen ohne klare Abgrenzung kann der Sprung vereinzelt zu weit gehen.

### 100 % lokal & datensparsam
Untertitel-Auswertung, Erkennung und Zwischenspeicherung laufen vollständig in deinem Chrome-Browser – ohne externe Server, ohne Konto, ohne Tracking. In `chrome.storage.local` werden lediglich dein An/Aus-Schalter sowie erkannte `{start, end}`-Zeitstempel für bis zu 200 Videos gespeichert (niemals Rohtranskripte). Es verlassen keinerlei Video-IDs, Untertitel oder Verlaufsdaten dein Gerät.  
Datenschutzerklärung: https://kelianschulz.github.io/sponsor-skip/privacy-policy.html

### Lizenzen & Datenquellen (nicht kommerziell)
Sponsor Skip ist kostenlos und Open Source (Code: MIT). Die enthaltenen Modelle basieren auf:
- **SponsorBlock**-Labels ([sponsor.ajay.app](https://sponsor.ajay.app)), lizenziert unter **CC BY-NC-SA 4.0** (Namensnennung, nicht kommerziell, Weitergabe unter gleichen Bedingungen).
- **ScriptSmith/sponsorblock-youtube-metadata-2024** ([Hugging Face](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024)), lizenziert unter **CC BY 4.0** (Namensnennung).

Aufgrund der SponsorBlock-Labels unterliegen die enthaltenen Modelle und die darauf basierende Weitergabe den Bedingungen von **CC BY-NC-SA 4.0** (nicht kommerziell, Namensnennung, Weitergabe unter gleichen Bedingungen).
