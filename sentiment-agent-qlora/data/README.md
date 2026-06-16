# Data Directory

Run `python scripts/prepare_data.py` from the project root.

The script creates:

- `data/processed/chnsenticorp`
- `data/processed/waimai_10k`
- `data/processed/online_shopping_10_cats`
- `data/processed/all`
- `data/llamafactory`

Each normalized row uses:

```json
{"text": "评论文本", "label": 1, "source": "chnsenticorp"}
```

The label convention is `1 = positive`, `0 = negative`.

