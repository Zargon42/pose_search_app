# Pose Library

[English version](README.md)

**Un'app di visione artificiale che funziona in locale e ti aiuta a trovare pose illustrate nella tua raccolta di riferimenti.**

Importa pagine da PDF, cartelle di immagini o archivi CBZ e ZIP. Controlla e correggi le figure rilevate, poi confronta la posa di una foto con i riferimenti approvati oppure sfoglia la raccolta per trovare ispirazione. L'app funziona sul tuo computer. I manga e le pagine da importare li fornisci tu.

![Suggerimenti di pose dalla raccolta dimostrativa](docs/screenshots/pose-suggestions.png)

<p align="center"><em>Le schermate mostrano illustrazioni originali generate per la demo.</em></p>

## Funzionalità

- **Crea una raccolta consultabile.** Importa PDF, immagini singole, cartelle e archivi CBZ o ZIP. Per ogni raccolta puoi indicare la fonte e le informazioni sui diritti d'uso.
- **Rileva e controlla le figure.** Suddividi le pagine in vignette, rileva le persone illustrate e stima la posizione delle articolazioni. Nell'editor puoi correggere ritagli, articolazioni, numero di persone ed etichette dei personaggi.
- **Confronta pose stimate da modelli diversi.** Confronta la posa di una foto con le figure nelle vignette approvate usando i punti del corpo rilevati con sufficiente confidenza da entrambi i modelli. Puoi anche sfogliare le vignette senza caricare una foto.
- **Decidi quali vignette includere.** Correggi i rilevamenti errati, aggiungi gli scheletri mancanti e approva le vignette singolarmente o in blocco. L'approvazione in blocco ignora i ritagli identici.
- **Mantieni i file sul tuo computer.** L'app elabora in locale le importazioni e le foto di ricerca. Usa ogni foto solo per la relativa richiesta di ricerca.

## Schermate

### Trova pose di riferimento

La vista dei suggerimenti filtra le vignette approvate per raccolta, numero di persone ed etichetta. Quando carichi una foto, la stessa vista mostra i risultati ordinati per distanza relativa tra le pose.

### Importa e controlla una raccolta

![Pagina della libreria con una vignetta in attesa di revisione](docs/screenshots/library-review.png)

Le importazioni vengono elaborate in background. Puoi seguirne l'avanzamento, leggere gli avvisi e annullarle. Le vignette in attesa di revisione entrano nei risultati di ricerca solo dopo l'approvazione.

### Correggi una posa rilevata

![Editor delle vignette con controlli per il ritaglio e lo scheletro](docs/screenshots/panel-editor.png)

L'editor sovrappone lo scheletro alla pagina originale. Puoi trascinare le articolazioni o inserirne le coordinate, ridisegnare il ritaglio, aggiungere o rimuovere una figura e indicare il numero di persone e le relative etichette.

## Come funziona

Quando apri Pose Library nel browser, FastAPI genera la pagina con Jinja e serve i file JavaScript e CSS da `/static`. Il browser usa lo stesso server locale per caricare file, salvare modifiche e ottenere i risultati tramite `/api/`.

```text
PDF / immagine / CBZ
       │
       ▼
Conversione delle pagine in immagini e segmentazione in vignette
       │
       ▼
Rilevamento delle persone illustrate → stima delle pose
       │
       ▼
Revisione e correzione manuale → catalogo delle vignette approvate
                                            ▲
Foto → stima della posa → confronto delle articolazioni
```

1. **Importazione.** FastAPI riceve i file in formato multipart, ne controlla tipi e dimensioni e li salva temporaneamente in locale. Affida l'importazione a `ImportManager` e risponde con lo stato HTTP `202 Accepted` e l'ID dell'operazione. La libreria controlla periodicamente l'avanzamento mentre un worker in background converte le pagine in immagini e le suddivide in vignette. Un modello YOLOX addestrato su HumanArt individua le persone, poi RTMPose stima lo scheletro di ogni figura rilevata.
2. **Revisione.** L'editor carica l'immagine originale tramite una route che consulta il catalogo, poi invia in JSON le modifiche al ritaglio, alle articolazioni e allo stato della revisione. FastAPI usa Pydantic per convalidare i campi della richiesta. Prima di salvare le modifiche, la route controlla che il ritaglio e le articolazioni rientrino nella pagina. SQLite conserva i metadati delle raccolte, la provenienza, lo stato della revisione e i dati delle pose. Le immagini delle pagine risiedono in una cartella locale.
3. **Ricerca.** Il browser invia la foto e i filtri facoltativi in formato multipart. MediaPipe stima fino a otto pose nella foto e il catalogo ordina le vignette approvate per distanza tra le pose. Il confronto usa 12 punti in comune tra i modelli, in corrispondenza di spalle, gomiti, polsi, anche, ginocchia e caviglie. Il calcolo tiene conto della confidenza, delle proporzioni dell'immagine, della scala e della traslazione. Per un confronto parziale servono almeno quattro punti in comune e il calcolo penalizza le corrispondenze con meno punti disponibili. FastAPI restituisce i risultati ordinati con le distanze, gli URL delle immagini e le coordinate per evidenziare la posa corrispondente. L'app usa la foto solo per quella richiesta.

## Tecnologie

| Area | Strumenti |
| --- | --- |
| Applicazione e API | Python 3.12, FastAPI, Uvicorn |
| Stima delle pose | MediaPipe, RTMPose, YOLOX, ONNX Runtime |
| Elaborazione di immagini e PDF | Pillow, NumPy, pypdfium2 |
| Salvataggio | SQLite |
| Interfaccia | Template Jinja, JavaScript senza framework, canvas HTML |
| Verifica | `unittest`, `TestClient` di FastAPI, immagini e PDF sintetici per i test |

## Avvio in locale

Ti serve Python 3.12. Lo script di configurazione scarica i file ufficiali dei modelli di stima delle pose (circa 150 MiB) nella cartella locale dei modelli, esclusa da Git.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python scripts/setup_pose_models.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Uvicorn carica l'app FastAPI da `app/main.py`. All'avvio, FastAPI inizializza il catalogo SQLite, avvia il gestore delle importazioni e prepara il rilevatore di pose per le foto. All'arresto, chiude il gestore e i rilevatori di pose. Usa un solo worker Uvicorn per libreria locale, così un unico gestore si occupa delle importazioni.

Apri [http://127.0.0.1:8000](http://127.0.0.1:8000). Per cambiare la cartella dei dati, imposta `POSE_DATA_DIR`. Per cambiare la cartella dei modelli, imposta `POSE_MODEL_DIR`.

## Verifica

```powershell
python -m unittest discover -s tests -v
```

I test verificano importazione, revisione e correzioni, ordinamento e filtri della ricerca, annullamento, provenienza, salvataggio, migrazione e convalida. I test della pipeline usano risposte simulate per verificare il comportamento dell'app. L'accuratezza dei modelli richiede una valutazione separata.

## Note tecniche e limiti

- **Revisione prima dell'indicizzazione.** Le vignette importate partono dallo stato in attesa. L'approvazione in blocco include le vignette in attesa con figure rilevate. Salta i ritagli identici pixel per pixel a quelli già approvati nella libreria o in precedenza nella stessa operazione. Le vignette senza figure rilevate restano in attesa di revisione manuale.
- **Limiti delle importazioni locali.** Ogni importazione può contenere fino a 20.000 file, con un massimo di 1 GiB per file e 4 GiB in totale. Il limite è di 10.000 pagine per PDF, 40 megapixel per immagine sorgente e 100 MiB per immagine in un archivio.
- **Interpretazione della distanza tra pose.** I risultati sono ordinati per distanza relativa tra le pose. Il confronto riguarda le singole figure, anche quando compaiono in gruppo. Valuta il primo risultato in base al riferimento che ti serve.
- **Limiti del rilevamento.** L'app può perdere figure in scorcio o molto stilizzate, vignette sovrapposte o prive di bordi e pose incomplete. Il numero di persone è una stima basata sugli scheletri rilevati.
- **Fonti e diritti d'uso.** Fornisci tu i materiali e verifica di avere le autorizzazioni necessarie. Le schermate mostrano la raccolta dimostrativa generata per il progetto.

## API

Mentre l'app è in esecuzione, puoi consultare i campi delle richieste e provare gli endpoint in [Swagger UI](http://127.0.0.1:8000/docs). Lo [schema OpenAPI](http://127.0.0.1:8000/openapi.json) è disponibile anche come JSON.

| Endpoint | Funzione |
| --- | --- |
| `POST /api/datasets/{dataset_id}/imports` | Avvia l'importazione in background dei file caricati |
| `GET /api/imports/{job_id}` / `POST /api/imports/{job_id}/cancel` | Controlla l'avanzamento o annulla un'importazione |
| `POST /api/datasets/{dataset_id}/accept-detected` | Approva in blocco le vignette con figure rilevate e salta i ritagli identici |
| `GET /api/panels/{panel_id}` / `PATCH /api/panels/{panel_id}` | Legge o aggiorna i dati di revisione di una vignetta |
| `POST /api/search` | Confronta una foto caricata con le vignette approvate |

## Posizione dei dati

Per impostazione predefinita, l'app salva i dati in `app/data/`, una cartella esclusa da Git. Contiene il database `catalog.sqlite3`, le pagine convertite in immagini in `pages/` e i caricamenti temporanei in `staging/`. Per fare un backup, arresta l'app prima di copiare la cartella. Dopo l'importazione, l'app elimina le copie temporanee dei PDF e degli archivi caricati.
