# Anforderung an das Edgeist-Handbuch (ergänzt)

Stand: 19. November 2026. Grundlage für `edgeist_handbuch.tex` / `edgeist_handbuch.pdf`.

## Vorgegeben

Das Handbuch ist die zentrale Dokumentation für alle, die Edgeist zum ersten Mal verwenden.
Es beschreibt:

1. wie Modelle auf einem oder auf mehreren Knoten laufen,
2. die Inferenz von Modellen auf Mikrocontrollern,
3. das Retraining von Modellen auf Mikrocontrollern,
4. die verteilte Inferenz in einem Netzwerk von Mikrocontrollern,
5. das verteilte Training auf Mikrocontrollern,
6. die unterstützten Modellarchitekturen, abgeleitet aus Blöcken und Verbindungen,
7. die unterstützten Blöcke und ihre Funktion, je Block ein Unterkapitel.

Dazu kommen diese Kapitel:

8. das Setup von Edgeist,
9. das Setup der Knoten, mit einem Unterkapitel je Boardvariante,
10. die expliziten Änderungen am Code, mit Unterkapiteln
    - Einführung einer Trennschicht für den Netzwerk-Layer,
    - Einführung neuer Blöcke und Verbindungen (für LSTM, GRU und MobileNet),
11. als Abschluss die Fehlerbehandlung, mit einem Unterkapitel je Board.

## Ergänzt

Gefunden in der Arbeit dieser Sitzung (Verlauf und Chatnachrichten), in den deutschen
Übersichten vom 18. November 2026 (`edgeist_vor_den_aenderungen.pdf`,
`edgeist_nach_den_aenderungen.pdf`, `anleitung_modell_exportieren_trainieren_vergleichen.pdf`),
im README, im CHANGELOG und in den Board-Dokumenten.

| Nr. | Ergänzung | Warum sie fehlt, woher |
| --- | --- | --- |
| E1 | **Vom PyTorch-Modell zum Gerät:** Export mit `nmcm` (Frontends, Pässe, Optionen), Modellformat NMCF mit Modellabbild und trainierbarem Abbild, Prüfen mit `validate_model.py` und `edgeist-desktop`, MLP-Generator | Ohne Export kein Modell auf dem Board; die Kapitel zu Inferenz und Training setzen ihn voraus |
| E2 | **Datentypen und Quantisierung:** fp32, fp16, int8 mit Maßstab und Nullpunkt je Tensor, Gewichtsmaßstab je Kanal, 8-Bit-Eingang (`inference_u8`) | Teil der Änderungen für MobileNet (2.1.0) |
| E3 | **Speicher:** Flash und RAM, `ScratchArena`, `MemoryPlanner`, `EDGEIST_BOARD_ARENA_BYTES`, Speicher beim Teil-Training, eingefrorene Blöcke direkt aus dem Flash | Häufigste Fehlerquelle (`OutOfMemory`), Grundlage jeder Board-Auswahl |
| E4 | **Checkpoints:** A/B-Slots, Prüfsumme, Commit-Marke, Rückfall auf den Auslieferungsstand, Region je Board (interner Flash, NOR-Flash beim N657), Reset und Stromausfall während des Commits, Zwei-Phasen-Commit im Cluster | Retraining ohne Sicherung geht beim Reset verloren; auf allen Boards getestet |
| E5 | **Netzwerk im Betrieb:** DHCP mit Link-Local-Rückfall, statische Adressen im Cluster, Meldung der Adresse an den Laptop (UDP-Broadcast, `net_discover.py`), Echo-Dienst (`net_echo.py`), Ports | In dieser Sitzung gebaut und getestet; vom Nutzer verlangt („an den Laptop weitergeben“, „Loopback“) |
| E6 | **Transports und Protokoll:** `host_loopback`, `posix_tcp`, `lwip_tcp` (mit Keepalive), `w5500`; gerahmtes Protokoll Version 2; Coordinator und Worker | Grundlage der verteilten Kapitel |
| E7 | **Verteilt am PC üben:** `examples/distributed_host` (mehrere Prozesse über TCP, Bit-Vergleich mit einem Gerät) | Einstieg ohne Boards |
| E8 | **Training am PC und am Gerät vergleichen** (`examples/train_compare`: Export, numpy/PyTorch, Geräteprogramm am Host und am Board, `compare.py`) | Zentrale Prüfmethode; auf F767, MCXN947, N657 und H563 gelaufen, auf dem MCBSTM32F200 mit einem GRU |
| E9 | **Testen und Prüfen am Host:** Presets (`host-debug`, `host-release`, `asan`, `ubsan`, `inference-only`), CTest, Python-Referenzmodell, Vergleich mit dem Stand 2.0.0 | Einsteiger brauchen einen sicheren ersten Schritt ohne Hardware |
| E10 | **Werkzeuge und Herstellerpakete:** `arm-none-eabi-gcc`, CMake, Ninja, Python/numpy, PyTorch (optional), OpenOCD von ST, pyOCD mit Pack, STM32CubeProgrammer mit SigningTool, ST-HAL und NXP-SDK; Entwicklungscontainer | In der Sitzung nach und nach installiert; Reihenfolge war nirgends beschrieben |
| E11 | **Hardware-Konfiguration von Hand statt STM32CubeMX/-IDE**, wo jede Einstellung liegt; Antwort auf die Frage nach STM32CubeIDE | Wunsch des Nutzers; Frage in der Sitzung |
| E12 | **Firmware-Konfiguration** über CMake-Variablen (`EDGEIST_BOARD_*`) und Presets, beide Anwendungen (`default`, `train_compare`) | Alle Board-Kapitel brauchen sie |
| E13 | **Konsole, LEDs, Flashen und Debuggen je Board**, mehrere Debugger gleichzeitig (`N6_PROBE`, Seriennummern, `/dev/serial/by-id`) | Ständig gebraucht; mehrere Fallstricke |
| E14 | **Takt und Messwerte:** höchster Takt je Board, Inferenz- und Trainingszeiten, Commit-Zeiten, Ethernet-Durchsatz, Cluster-Zeiten | Vom Nutzer verlangt („höchstmöglicher Takt“), am Board gemessen |
| E15 | **Ein neues Board hinzufügen:** Schnittstellen `edgeist_board.h`, `edgeist_netif.h`, `edgeist_net.h`, `board_platform.hpp`, `FlashDriver`, `CycleTimer`; Vorgehen in Stufen | Ziel der ersten Portierungs-Dokumentation; Grundlage für weitere Boards |
| E16 | **Weitere Code-Änderungen** neben den beiden vorgegebenen Unterkapiteln: Board-Struktur und Plattformtreiber, wiederhergestellte Funktionen (Verlustfunktionen, Checkpoints, Verteilung, Transports), Korrekturen aus den Hardwaretests, Verhaltensänderungen und Kompatibilität (Layout 2/3, Protokoll Version 2) | Ohne sie ist das Kapitel „explizite Änderungen“ unvollständig |
| E17 | **Fehlerbehandlung allgemein:** `Status`/`ErrorCode`, Abbruch mit roter LED, typische Meldungen von Runtime, Exporter, Cluster und Skripten, Vorgehen mit dem Debugger (PC, Fault-Register, `addr2line`, Variablen lesen); zusätzlich Netzwerk und Cluster | Ergänzt die Unterkapitel je Board |
| E18 | **Stand der Prüfung und Grenzen:** was am Board gelaufen ist und was nicht (PyTorch, W5500, verschmolzenes HardSwish, einmaliger Handshake-Timeout, Kaltstart des N657 nach dem Programmieren) | README sagte noch „nothing has run on hardware“; Einsteiger müssen wissen, worauf sie sich verlassen können |
| E19 | **Anhänge:** Kurzreferenz der Befehle, CMake-Variablen, Ports, Glossar, weiterführende Dokumente | Nachschlagen |
| E20 | **Board ohne serielle Konsole** (Keil MCBSTM32F200): Ausgabe über den Debugger (RTT), `console.py`, CMSIS-DAP-Adapter (ULINK), kleines RAM (`ARENA_BYTES`, `LWIP_DEFINITIONS`), Board ohne FPU | Nachträglich angebundenes fünftes Board; Muster für weitere Boards mit wenig RAM oder ohne VCOM |
| E21 | **Robuste Link-Behandlung:** PHY verliert seine Konfiguration (F767), Link-Check folgt Geschwindigkeit und Duplex, Wiederholung nach Kollision, Adresse bleibt bei Link-Verlust; `verify_image` nicht bei laufender Firmware | Fehlerbild „Ping geht, TCP nicht“ am Board gefunden; ohne Erklärung kaum zu diagnostizieren |
