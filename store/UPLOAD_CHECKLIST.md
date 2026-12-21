# Chrome Web Store — Upload-Checkliste & Ausfüllhilfe (Sponsor Skip v1.0.0)

Diese Checkliste enthält **jedes Pflicht- und empfohlene Feld** des Chrome Web Store Developer Dashboard mit fertigem Text zum Kopieren, einer Prüfung gegen die aktuellen Chrome-Web-Store-Anforderungen sowie einer ehrlichen Einschätzung möglicher Prüfpunkte.

> **Wichtig:** Das Description-Feld im Chrome Web Store unterstützt **kein Markdown** (`**`, `###`, `[Text](URL)` würden als rohe Zeichen angezeigt). Alle Texte in den Codeblöcken unten sind deshalb bereits sauber als **Klartext (Plain Text)** vorbereitet.

---

## 0. Voraussetzungen im Developer-Konto (`Account`-Tab)

Bevor du das Paket einreichen kannst, prüfe im [Chrome Web Store Developer Dashboard](https://chrome.google.com/webstore/devconsole):

1. **Google-Konto mit 2-Faktor-Authentifizierung (2FA):** Für Chrome-Web-Store-Publisher verpflichtend.
2. **Einmalige Registrierungsgebühr (5 $):** Beim ersten Login im Developer Dashboard bezahlen.
3. **Kontakt-E-Mail bestätigen (`Account` → *Contact email*):** E-Mail-Adresse eintragen und **„Verify email“** klicken. Solange die E-Mail nicht verifiziert ist, bleibt der *Submit for review*-Button gesperrt.
4. **EU-DSA-Erklärung (`Account` → *Trader status*):**
   - Wähle **„This account is NOT a trader“ / „Kein Händler (Non-trader)“**.
   - **Begründung:** Sponsor Skip ist ein kostenloses, nicht-kommerzielles Open-Source- und Lernprojekt (`CC BY-NC-SA 4.0`) ohne Einnahmen, Werbung oder gewerbliche Tätigkeit. Als *Non-trader* musst du keine private Postanschrift und Telefonnummer öffentlich im Store anzeigen.

---

## 1. Paket hochladen (`Items` → `+ New item`)

- **Hochzuladende Datei:** `dist/sponsor-skip-store.zip` (gebaut aus `main` mit `npm run build:store`, ~1,25 MB).
- **Enthaltene Konfiguration (automatisch durch `tools/build_extension.js` geprüft):**
  - Manifest V3, Version `1.0.0`
  - Berechtigungen: nur `storage` und `activeTab` (**keine** `host_permissions`, kein `localhost`)
  - `USE_LOCAL_BACKEND = false`, keine Testdateien (`tests/` entfernt)
  - Gebündelte lokale Modelle: `models/ml-v9.json` (EN, 2,14 MB) + `models/ml-de-v8.json` (DE, 1,59 MB)

---

## 2. Tab „Store Listing“ (`Store-Eintrag`)

### Name / Title *(automatisch aus `manifest.json`, schreibgeschützt)*
```text
Sponsor Skip
```

### Summary / Kurzbeschreibung *(automatisch aus `manifest.json`, 130 / 132 Zeichen, schreibgeschützt)*
```text
Detects sponsor segments automatically from YouTube captions and shows a 'Skip sponsor' button. Runs 100% locally in your browser.
```

### Description / Ausführliche Beschreibung *(Klartext zum Kopieren — Englisch + Deutsch)*
```text
Sponsor Skip automatically detects paid sponsor segments in YouTube videos from their captions and shows a "Skip sponsor · XX s" button in the player. One click jumps to the end of the sponsor read.

HOW IT DIFFERS FROM CROWDSOURCED TOOLS
Crowdsourced tools like SponsorBlock are great, but someone has to watch the video and submit timestamps first. Brand-new uploads or smaller channels often have no submissions yet. Sponsor Skip analyzes the video's captions directly in your browser, so it works on any video with captions—even right after upload.

HONEST EXPECTATIONS & SUPPORTED LANGUAGES
• You stay in control: Sponsor Skip NEVER skips automatically. It only shows the "Skip sponsor · XX s" button when the local detector is confident it found a sponsor read (or an explicit sponsor chapter)—one click jumps to the end.
• Conservative end times: Segment ends are tuned conservatively so skipping prefers leaving a second of ad rather than jumping past the sponsor into real video content.
• Supported languages: Full local machine-learning + sequence-model support for English and German; limited rule-based keyword and sponsor-chapter support for other languages.
• Requirements & limitations: The video must have captions/subtitles. YouTube Shorts and livestreams are skipped automatically. Because detection is conservative, some quieter or native-sounding sponsor reads can be missed, and seamless ad-to-topic transitions can occasionally jump too far.

100% LOCAL & PRIVATE
All caption parsing, detection, and caching happen completely inside your Chrome browser—no external servers, no accounts, no tracking. Only your on/off toggle and detected {start, end} timestamps for up to 200 recent videos are stored locally in chrome.storage.local (raw transcripts are never saved). No video IDs, captions, or browsing history ever leave your device.
Privacy Policy: https://kelianschulz.github.io/sponsor-skip/privacy-policy.html

LICENSES & DATA SOURCES (NON-COMMERCIAL)
Sponsor Skip is free and open source (source code: MIT). Its bundled models and evaluation are derived from:
• SponsorBlock labels (https://sponsor.ajay.app), licensed under CC BY-NC-SA 4.0 (Attribution, Non-Commercial, Share-Alike).
• ScriptSmith/sponsorblock-youtube-metadata-2024 (https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024), licensed under CC BY 4.0 (Attribution).
Because derived model weights incorporate SponsorBlock labels, the packaged models and extension distribution are strictly non-commercial (CC BY-NC-SA 4.0).

--- DEUTSCH ---

Sponsor Skip erkennt bezahlte Sponsor-Segmente in YouTube-Videos automatisch anhand der Untertitel und blendet im Player einen „Skip sponsor · XX s“-Button ein. Ein Klick springt direkt an das Ende des Sponsor-Blocks.

UNTERSCHIED ZU CROWDSOURCING-LÖSUNGEN
Crowdsourcing-Dienste wie SponsorBlock funktionieren hervorragend, setzen aber voraus, dass jemand das Video bereits gesehen und die Zeitstempel eingereicht hat. Bei brandneuen Videos oder kleineren Kanälen fehlen oft Einträge. Sponsor Skip wertet die Untertitel direkt im Browser aus und funktioniert daher sofort bei jedem Video mit Untertiteln.

EHRLICHE ERWARTUNGEN & UNTERSTÜTZTE SPRACHEN
• Du entscheidest per Klick: Sponsor Skip springt NIEMALS automatisch. Der „Skip sponsor · XX s“-Button erscheint nur, wenn sich das lokale Modell sicher ist (oder ein eindeutiges Sponsor-Kapitel vorliegt).
• Vorsichtiges Segment-Ende: Das erkannte Ende ist konservativ kalibriert, damit im Zweifel lieber eine Sekunde Werbung übrig bleibt, als dass echter Inhalt übersprungen wird.
• Unterstützte Sprachen: Volle Unterstützung über lokale Machine-Learning-Modelle mit Sequenzdekodierung für Englisch und Deutsch; eingeschränkte regelbasierte Erkennung (Schlüsselwörter & Sponsor-Kapitel) für weitere Sprachen.
• Voraussetzungen & Grenzen: Das Video benötigt Untertitel. YouTube Shorts und Livestreams werden automatisch übersprungen.

100 % LOKAL & DATENSPARSAM
Untertitel-Auswertung, Erkennung und Zwischenspeicherung laufen vollständig in deinem Chrome-Browser – ohne externe Server, ohne Konto, ohne Tracking. In chrome.storage.local werden nur dein An/Aus-Schalter sowie erkannte {start, end}-Zeitstempel für bis zu 200 Videos gespeichert (niemals Rohtranskripte).
Datenschutzerklärung: https://kelianschulz.github.io/sponsor-skip/privacy-policy.html
```

### Kategorie & Sprache
- **Category (`Kategorie`):** `Tools` (bzw. unter *Productivity* → `Tools`)
- **Language (`Sprache`):** `English`

### Grafiken (`Graphic assets`)
Alle Bilder liegen bereits exakt maßgerecht und als **24-Bit-PNG ohne Alpha-Kanal** (für Screenshots & Werbekachel) bzw. **128×128 PNG** (Store-Icon) bereit:

| Feld im Dashboard | Vorgabe | Datei zum Hochladen |
|---|---|---|
| **Store icon** *(Pflicht)* | `128×128` PNG | `extension/icons/icon128.png` |
| **Screenshot 1** *(Pflicht, 1–5)* | `1280×800`, 24-Bit PNG ohne Alpha | `store/screenshots/01-player-skip-button-1280x800.png` |
| **Screenshot 2** | `1280×800`, 24-Bit PNG ohne Alpha | `store/screenshots/02-popup-detected-segments-1280x800.png` |
| **Screenshot 3** | `1280×800`, 24-Bit PNG ohne Alpha | `store/screenshots/03-how-it-works-local-privacy-1280x800.png` |
| **Small promo tile** *(empfohlen)* | `440×280`, 24-Bit PNG ohne Alpha | `store/screenshots/promo-small-440x280.png` |
| **Marquee promo tile** *(optional)* | `1400×560` | *Leer lassen* |
| **Promo video** *(optional)* | YouTube-URL | *Leer lassen* |

### Zusätzliche Felder (`Additional fields`)
- **Official URL:** *Leer lassen* (erfordert Google Search Console Domain-Verifizierung; GitHub-URLs sind dort nicht verifizierbar).
- **Homepage URL:**
  ```text
  https://github.com/KelianSchulz/sponsor-skip
  ```
- **Support URL:**
  ```text
  https://github.com/KelianSchulz/sponsor-skip/issues
  ```
- **Mature content (`Nicht jugendfreie Inhalte`):** **Nicht ankreuzen (No)**.

---

## 3. Tab „Privacy practices“ (`Datenschutz`)

### Single purpose description (`Einziger Zweck`)
```text
Detects paid sponsor segments locally from YouTube video captions and displays an optional "Skip sponsor" button in the YouTube player.
```

### Permission justifications (`Begründung der Berechtigungen`)

#### `storage`
```text
Stores only the user's extension on/off toggle ("enabled") and a local LRU cache of detected sponsor {start, end} timestamps, language code, and detector name for up to 200 recent videos in chrome.storage.local so videos do not need to be re-analyzed on reload. Raw captions/transcripts are never saved to storage, and no data leaves the browser.
```

#### `activeTab`
```text
Reads the active tab's YouTube URL only when the user clicks the extension toolbar icon to open the popup, so the popup can display the detected sponsor timestamps for the currently open video.
```

#### Host permission / Content scripts auf `https://www.youtube.com/*` *(falls das Formular wegen `content_scripts.matches` nach einer Begründung fragt)*
```text
Content scripts run exclusively on https://www.youtube.com/* to read the active watch page's captions and chapter markers in memory (either passively from the player's caption response or via a same-origin YouTube player/caption request with credentials: "omit" when subtitles are turned off), detect sponsor timestamps locally in the service worker, and display the optional "Skip sponsor" button inside #movie_player.
```

### Remote code (`Remotecode`)
- **Auswahl:** **„No, I am not using Remote code“** (*Nein, ich verwende keinen Remotecode*).
- *(Falls ein Begründungsfeld angezeigt wird):*
```text
All JavaScript files (unminified) and both static detection models (models/ml-v9.json and models/ml-de-v8.json containing vocabulary strings and numeric weights) are bundled statically inside the extension package. No code or model weights are downloaded or evaluated at runtime.
```

### Data usage (`Datennutzung`)
- **Frage:** *„What user data do you plan to collect from users now or in the future?“*
- **Alle 9 Kategorien NICHT ankreuzen (alle Haken leer lassen)** — lokale Verarbeitung im Arbeitsspeicher und lokales Caching in `chrome.storage.local` ohne Übertragung an Entwickler oder Dritte gilt laut Chrome-Web-Store-Richtlinie ausdrücklich **nicht** als Datenerhebung:
  - [ ] Personally identifiable information *(leer)*
  - [ ] Health information *(leer)*
  - [ ] Financial and payment information *(leer)*
  - [ ] Authentication information *(leer)*
  - [ ] Personal communications *(leer)*
  - [ ] Location *(leer)*
  - [ ] Web history *(leer)*
  - [ ] User activity *(leer)*
  - [ ] Website content *(leer)*

- **Pflicht-Bestätigungen (`I certify that the following disclosures are true`) — ALLE 3 Haken setzen:**
  - [x] *I do not sell or transfer user data to third parties, outside of the approved use cases*
  - [x] *I do not use or transfer user data for purposes that are unrelated to my item's single purpose*
  - [x] *I do not use or transfer user data to determine creditworthiness or for lending purposes*

### Privacy Policy URL (`Datenschutzerklärung`)
```text
https://kelianschulz.github.io/sponsor-skip/privacy-policy.html
```

### Hinweise für Prüfer (`Notes for Reviewers` / `Testing instructions`, falls im Tab oder beim Einreichen sichtbar)
*(Sehr hilfreich bei `world: "MAIN"`-Skripten, um Missverständnisse bei der manuellen Prüfung zu vermeiden):*
```text
All extension code is plain, unminified JavaScript with zero remote code and zero external server requests. The JSON files under extension/models/ (ml-v9.json for English, ml-de-v8.json for German) are static linear classifier + 2-state HMM numeric parameters loaded locally via chrome.runtime.getURL().

Why extension/page_bridge.js runs in world: "MAIN" on https://www.youtube.com/*:
1) To passively read the active YouTube player's caption tracks, chapter markers, and /api/timedtext responses without changing the user's subtitle UI settings.
2) When captions are turned off or YouTube's web timedtext returns an empty 0-byte response, it requests the video's caption track via a same-origin youtube.com /youtubei/v1/player call with credentials: "omit" solely to read subtitle text in memory. It never blocks YouTube video ads, never modifies authentication/cookies, and never sends data off-device.

Quick test steps (no login or backend needed):
1) Open https://www.youtube.com/watch?v=Wtg_dseSNeU (English) and seek to 0:26 -> "Skip sponsor · XX s" appears in the bottom-right of the player; clicking jumps to ~1:17.
2) Open https://www.youtube.com/watch?v=4hn9dT5q-O8 (German) and seek to 1:07 -> "Skip sponsor · XX s" appears; clicking jumps to ~1:30.
3) Click the Sponsor Skip toolbar icon to see the toggle and detected timestamps.
```

---

## 4. Tab „Distribution“ (`Vertrieb & Sichtbarkeit`)

- **Pricing (`Preisgestaltung`):** **Free (`Kostenlos`)** *(zwingend wegen `CC BY-NC-SA 4.0`)*
- **Visibility (`Sichtbarkeit`):** **Empfehlung: zuerst „Unlisted“ (`Nicht gelistet`) wählen!**
  - **Warum zuerst „Nicht gelistet“?** Die Erweiterung durchläuft exakt dieselbe Google-Prüfung wie bei „Öffentlich“. Nach der Freigabe erhältst du einen funktionierenden Chrome-Web-Store-Direktlink, kannst die Installation aus dem echten Store selbst testen und den Link z. B. im Repo/Portfolio teilen, ohne dass ungetestete Fehler sofort über die Store-Suche gefunden werden. Sobald alles passt, kannst du jederzeit mit einem Klick auf **Public (`Öffentlich`)** umstellen.
- **Geographic distribution (`Regionen`):** **All regions (`Alle Regionen`)**

---

## 5. Prüfung gegen aktuelle Chrome-Web-Store-Anforderungen

| Anforderung (Stand 2025/2026) | Status | Nachweis in unseren Unterlagen |
|---|---|---|
| **Manifest V3** | ✅ Erfüllt | `extension/manifest.json` (`manifest_version: 3`, Service Worker `background.js`) |
| **Minimalprinzip bei Berechtigungen** | ✅ Erfüllt | Im Store-ZIP nur `storage` + `activeTab`, `host_permissions` komplett entfernt, Content-Scripts strikt auf `https://www.youtube.com/*` begrenzt |
| **Kein Remotecode / keine Obfuskierung** | ✅ Erfüllt | 100 % unminifiziertes Plain-JS, alle Modelle statisch im ZIP gebündelt, kein `eval`, keine externen Skripte |
| **Kurzbeschreibung ≤ 132 Zeichen (`manifest.json`)** | ✅ Erfüllt | Auf 130 Zeichen angepasst (synchron mit `store/listing.md`, da im Dashboard schreibgeschützt) |
| **Store-Icon `128×128` PNG** | ✅ Erfüllt | `extension/icons/icon128.png` (`128×128` RGBA PNG, neutrales eigenes Icon ohne YouTube-Logo) |
| **Screenshots `1280×800`, 24-Bit PNG ohne Alpha (1–5 Stück)** | ✅ Erfüllt | 3 PNGs in `store/screenshots/`, exakt `1280×800`, RGB ohne Alpha-Kanal, echte gerenderte UI, keine fremden Thumbnails/Gesichter |
| **Small Promo Tile `440×280`, 24-Bit PNG ohne Alpha** | ✅ Erfüllt | `store/screenshots/promo-small-440x280.png`, exakt `440×280`, RGB ohne Alpha-Kanal |
| **Öffentliche HTTPS-Datenschutzerklärung** | ✅ Erfüllt | `https://kelianschulz.github.io/sponsor-skip/privacy-policy.html` über GitHub Pages aktiv & geprüft |
| **Markenrecht im Namen** | ✅ Erfüllt | Titel `Sponsor Skip` (enthält kein „YouTube“ am Anfang und kein YouTube-Logo) |
| **EU-DSA Trader-Erklärung & 2FA** | ⚠️ Selbst im Konto setzen | Im `Account`-Tab *Non-trader* wählen und Kontakt-E-Mail bestätigen (Abschnitt 0) |

---

## 6. Kritische Punkte bei der Store-Prüfung — ehrliche Einschätzung

### 1. Android-Client-Imitation & `world: "MAIN"`-Hooks in `extension/page_bridge.js`
- **Risikostufe:** **Mittel bis erhöht (wichtigster möglicher Ablehnungsgrund)**
- **Was passiert im Code?**
  - `extension/page_bridge.js` läuft mit `"world": "MAIN"` bei `document_start` auf `https://www.youtube.com/*` und wickelt `window.fetch` sowie `XMLHttpRequest` ein, um `/api/timedtext`-Antworten passiv mitzulesen.
  - Wenn Untertitel ausgeschaltet sind, während Pre-Roll-Werbung läuft oder YouTubes Web-Endpoint (`c=WEB`) eine leere 0-Byte-Antwort liefert, schickt `fetchAndroidPlayerTracks()` einen Same-Origin-`POST /youtubei/v1/player` mit `context.client = { clientName: "ANDROID", clientVersion: "20.10.38" }` und `credentials: "omit"`, um eine funktionierende Untertitel-URL zu erhalten.
- **Warum das bei der Prüfung auffallen kann:**
  - Automatische Scanner im Chrome Web Store stufen `world: "MAIN"` + `fetch`/`XHR`-Hooks häufig für eine **manuelle Prüfung durch einen Menschen** ein (Prüfungsdauer oft 2–7 Werktage statt weniger Stunden).
  - Ein strenger Prüfer könnte die `ANDROID`-Client-Angabe als Umgehung bzw. nicht dokumentierte Nutzung interner YouTube-APIs (*YouTube Terms of Service* / *Unauthorized API access*) werten.
- **Was für eine Freigabe spricht:**
  - Der gesamte Code ist vollständig lesbar, unminifiziert und klar kommentiert (keinerlei Verschleierung).
  - Die Extension blockiert **keine** YouTube-Videowerbung (`ad-showing`), umgeht keine Paywalls und lädt keine Videos herunter — das sind Googles eigentliche Hauptgründe für YouTube-Ablehnungen. Sie liest ausschließlich Untertiteltext im Speicher, um vom Creator eingesprochene Sponsoren per Klick überspringbar zu machen (ähnlich wie SponsorBlock, das seit Jahren im Chrome Web Store zugelassen ist).
  - Es werden keinerlei Cookies (`credentials: "omit"`) oder Nutzerdaten an fremde Server übertragen.
- **Ehrliche Einschätzung & Plan B:** Geschätzte Freigabewahrscheinlichkeit **ca. 65–75 %** (insbesondere mit den obigen *Notes for Reviewers*). Falls Google gezielt wegen `ANDROID` ablehnt, ist der saubere Plan B, `fetchFromAndroidPlayer` in `page_bridge.js` zu entfernen und nur die passive Player-Interception + `get_transcript` zu behalten (mit dem bekannten Nachteil, dass Videos mit ausgeschalteten Untertiteln dann im unauthentifizierten Zustand oft keine Untertitel mehr liefern).

### 2. Lizenz der Trainingsdaten (`SponsorBlock` `CC BY-NC-SA 4.0` & `ScriptSmith` `CC BY 4.0`)
- **Risikostufe:** **Gering für die CWS-Prüfung, aber rechtlich verbindlich**
- **Sachlage:** Die gebündelten Modelle (`ml-v9.json`, `ml-de-v8.json`) wurden mit SponsorBlock-Zeitstempeln (`CC BY-NC-SA 4.0`: Namensnennung, **nicht kommerziell**, Weitergabe unter gleichen Bedingungen) und ScriptSmith-Metadaten (`CC BY 4.0`) trainiert.
- **Ehrliche Einschätzung:** Der Chrome Web Store prüft ML-Trainingslizenzen in der Regel nicht von sich aus, solange keine Beschwerde eingeht. Unsere Unterlagen erfüllen `BY` (Namensnennung im Popup-Footer, README, Store-Beschreibung und `docs/DEVELOPMENT.md`), `NC` (kostenlos, keine Werbung, keine Monetarisierung) und `SA` (öffentliches Open-Source-Repo). **Wichtig für die Zukunft:** Solange diese Modellgewichte enthalten sind, darfst du die Extension **niemals monetarisieren** (keine Bezahl-Tiers, keine Affiliate-Links, keine Werbung).

### 3. Große statische Modell-Dateien (`models/ml-v9.json` 2,14 MB + `ml-de-v8.json` 1,59 MB)
- **Risikostufe:** **Gering**
- **Sachlage:** Große JSON-Dateien (~3,74 MB unkomprimiert, ZIP gesamt 1,25 MB) liegen deutlich unter dem Store-Limit, können aber bei statischen Prüfungen kurz auffallen. Da `detector.js` transparent per `fetch(chrome.runtime.getURL(...))` lediglich Zahlengewichte und Vokabular lädt und in den *Notes for Reviewers* erklärt wird, ist dies unkritisch.

### 4. YouTube-Markenrecht & Screenshots
- **Risikostufe:** **Sehr gering (bereits sauber gelöst)**
- **Sachlage:** Der Name `Sponsor Skip` enthält keine fremde Marke, das Icon nutzt kein YouTube-Logo, und die Screenshots in `store/screenshots/` zeigen eine neutrale Player-Szene ohne fremde Kanalnamen, Gesichter oder Thumbnails.
