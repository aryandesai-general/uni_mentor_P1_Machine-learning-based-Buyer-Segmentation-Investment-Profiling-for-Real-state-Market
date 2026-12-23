# Real estate buyer segmentation

**Aryan Desai · Data Science Intern · Unified Mentor, in collaboration with Parcl Co. Limited · October 2026**

What distinguishes buyers in this portfolio? Across 7,305 sold units, the clearest distinction in the four-group model is where the buyer lives. Average purchases are similar across groups, ranging from 3.53 to 3.68 units per buyer. The notebook shows how that conclusion changes when geography is removed.

## Run the project

From the extracted project directory on macOS, use Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/main_pipeline.py
python -m streamlit run code.py
```

The dashboard opens in a browser. Change the algorithm or group count to explore alternative partitions. The country, region, client type and purpose filters apply after the model has been fitted.

To work through the analysis, stop Streamlit with Control-C or open a second terminal with the same virtual environment active.

```bash
jupyter notebook notebooks/Machine_Learning_Buyer_Segmentation_End_to_End.ipynb
```

## Files to start with

| File | What it contains |
| --- | --- |
| `RESEARCH_PAPER.md` | Study question, methods, comparison, segment findings and limitations |
| `data/raw_clients.csv`, `data/raw_listings.csv` | The two supplied inputs |
| `src/main_pipeline.py` | Cleaning, encoding, model comparison and four-group export |
| `data/model_comparison.csv` | Scores for both algorithms at every candidate group count |
| `data/clustered_buyer_profiles.csv` | Buyer-level features, assignments and two PCA coordinates |
| `code.py` | Interactive exploration of results |
| `notebooks/` | Worked analysis, plots and geography sensitivity check |

The numbered scripts in `src/` implement the reporting pipeline. Other supplied helper modules are experimental. For example, the recommender expects budget, bedrooms and desired return, which are absent from the two input tables.

The raw client file includes names and birth dates. Dataset provenance and redistribution terms were not supplied. Check permission before publishing the raw or cleaned client files.
