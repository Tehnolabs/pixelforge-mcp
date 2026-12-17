# PixelForge MCP

MCP server for image and video generation, editing, analysis and transformation with Google Gemini models. It runs over stdio and works with any MCP client. The stack is Python 3.11+, FastMCP and google-genai.

Where to read more:

- `README.md`: what users see. Install, configure, tools, models.
- `docs/configuration.md`: settings, limits, schemas and the protocol behavior.
- `docs/development.md`: the rules for changing server code. Read the matching section before you edit a handler, a result model, a middleware or the plugin bundle.
- `docs/adr/`: design records. `006-nano-banana-3.md` explains the default image model.
- `CONTRIBUTING.md`: the human contributor guide. `REVIEW.md`: what reviewers check.

## Commands

Set up once:

```bash
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
```

Run these before you open a PR:

```bash
black src/ tests/
ruff check src/ tests/
mypy src/
pytest tests/unit/ -q
```

Other commands:

```bash
pytest tests/unit/test_validation.py -v                         # one file
pytest tests/integration/ -v                                    # live billed calls, needs credentials
PIXELFORGE_UPDATE_SCHEMAS=1 pytest tests/unit/test_results.py   # rewrite the output schema fixture
python scripts/set_version.py X.Y.Z                             # set the version everywhere
claude plugin validate --strict ./plugins/pixelforge && claude plugin validate .
```

Unit tests need no credentials. CI runs them with `FASTMCP_MCP_CAMELCASE_COMPAT=false`.

## Project map

```
src/pixelforge_mcp/
├── server.py          tool handlers, middleware and helpers
├── catalog.py         TOOL_CATALOG: group, billing, history and file flags per tool
├── results.py         result models: each tool's outputSchema and payload
├── config.py          Pydantic config, YAML loading, VERSION
├── guard.py           billed-call limits
├── timeouts.py        retry policy and tool timeouts
├── icons.py           server and tool icons (files in assets/)
├── instructions.py    routing rules sent to every client
├── templates/         curated prompt templates (prompts.yaml)
└── utils/
    ├── validation.py  input models, constants and parameter types
    ├── api_client.py  ImagenAPIClient (Gemini API or Vertex AI)
    ├── history.py     generation history file
    ├── templates.py   template library
    └── transforms.py  crop, resize, rotate and other local edits
```

A request flows from the MCP client to a handler in `server.py`. The handler validates input with `validation.py`, calls `api_client.py`, and returns a typed result from `results.py`.

Most changes touch `validation.py`, `api_client.py`, `server.py` and `results.py`. A new tool also needs a `catalog.py` entry.

## Code style

- Black with line length 88, Ruff with the E, F, I, N and W rules, and mypy in strict mode. All three are set in `pyproject.toml`.
- Write plain, short sentences in docs and comments. No em dashes in public text.
- Log prompt text only at DEBUG. INFO lines carry the tool, its settings and file paths. Use %-style arguments in log calls.
- Configure logging in `main()`, never at import.
- Declare every package the code imports directly. When you raise a dependency floor, change `pyproject.toml` and `ci/constraints-min.txt` together.

## Git workflow

- Branch from `main`. Branch prefixes: `feat/`, `fix/`, `docs/`, `chore/`.
- Commit subjects and PR titles use `type(scope): action`, for example `fix(server): report the package version in serverInfo`.
- The action is imperative and lower case, with no trailing period. Keep the subject near 50 characters and under 70.
- Types: `feat`, `fix`, `chore`, `docs`, `test`, `refactor`, `ci`, `perf`.
- Scopes: `server`, `api-client`, `validation`, `history`, `plugin`, `registry`, `deps`, `ci`. Leave the scope out when a change spans several areas.
- After the subject, add a blank line and two or three plain sentences on what changed and why.
- Open the PR against `main` with a clear description.

## Rules that break things

`docs/development.md` explains each rule and names the functions.

- A new tool needs `validation.py`, `api_client.py`, `server.py`, `results.py`, `catalog.py` and tests. It also needs entries in the tables in `tests/unit/test_protocol.py`.
- Return every failure through `_fail(...)` or `_invalid(e)`. Build every success with `ok(<Model>(...))`.
- Never give the `model` parameter an enum.
- Run blocking work in `asyncio.to_thread`. That means image encode and decode, file reads and writes, and history writes. Write outputs through `write_atomically`.
- Validate input paths with `_validate_image_path` or `_validate_video_file_path`. Claim output paths with `_claim_paths`, `_claim_output_path` or `_claim_generated_paths`.
- Give every billed tool `timeout=tool_timeout("<name>")`. List tools that can start long renders in `LONG_IMAGE_TOOLS`.
- Do not add a `ctx: Context` parameter to a handler. Report progress through the helpers in `server.py`.
- Do not catch `BaseException` or `asyncio.CancelledError` around API calls.
- Build the API client lazily. Never create it at import or in the lifespan.

## Testing

- Add tests in `tests/unit/` for new validation rules and client behavior. The tests mirror the source files. `docs/development.md` says what each file covers.
- Write real input files with `write_image` from `tests/unit/images.py`. An empty `.png` is refused.
- pytest turns `FastMCPDeprecationWarning` into an error. Use the snake_case protocol fields: `input_schema`, `is_error` and `structured_content`.
- A test that sets `server._client` gives it `aclose = AsyncMock()`.
- After an intended change to a result model, rewrite `tests/unit/fixtures/output_schemas.json` with the command above.

## Plugin bundle

`plugins/pixelforge/` is one plugin for Claude Code, Codex and Cursor. Its skills follow the Agent Skills standard: `name` equals the directory name, and a `SKILL.md` stays under 200 lines.

Never add a root `plugin.json`, `.mcp.json` or `mcp.json` to that directory. Run both `claude plugin validate` commands after a change there.

## Versions and releases

- Ask the user before you bump the version.
- Set it with `python scripts/set_version.py X.Y.Z`. Then add a CHANGELOG entry under the new version.
- Releases are manual. On `main`, with the version bumped, run `gh release create vX.Y.Z --generate-notes`. The `python-publish.yml` workflow then uploads to PyPI and lists the release in the MCP Registry.
- Keep the `mcp-name` marker in `README.md` equal to the `name` in `server.json`.

## Boundaries

Always:

- Add or update tests with the change.
- Run Black, Ruff, mypy and the unit tests before you open a PR.
- Fix lint and test failures you find, including ones that were there before.

Ask first:

- Bumping the version or creating a release.
- Raising a dependency floor.
- Removing a deprecated result key. It needs a CHANGELOG note and skill updates in the same release.

Never:

- Call a billed tool from a unit or protocol test.
- Write to stdout before the MCP handshake. Keep `mcp.run(show_banner=False)`.
- Commit credentials, key files, project IDs or service-account emails. The repository is public.
- Use a `GITHUB_TOKEN` workflow to create a release. GitHub does not let it start the PyPI workflow.
- Add `ctx.info`, `ctx.log` or `client_log_level`. MCP logging is deprecated in the 2026-07-28 specification.
