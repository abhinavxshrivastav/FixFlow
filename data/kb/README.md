# Knowledge packs

Each `*.json` file in this folder adds troubleshooting articles for one device group from `data/devices.json`:

```json
{
  "group": "washer",
  "articles": [
    {
      "id": "not-draining",
      "title": "Washing machine does not drain",
      "content": "## Check the drain hose\nMake sure the drain hose is not kinked or blocked. ...\n## Clean the drain filter\n...",
      "source": "Where the facts came from (shown to maintainers only, never sent in a plan)"
    }
  ]
}
```

Rules:
- `content` uses `## Heading` sections with short imperative sentences, like the kit's articles. The engine only builds steps that the text supports.
- No web links (`http`, `www.`) inside `title` or `content`. The contract gate removes them anyway, but keep them out.
- Write the articles in your own words. Don't paste text from manufacturer manuals or support pages: they are copyrighted, and this repo is public. Put the page you used in `source`.
- A search for a complaint only sees articles of that complaint's device group, so a phone article can't answer a washer complaint.
