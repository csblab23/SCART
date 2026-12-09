## Use SCART with Claude (no coding needed)

Open this repository in Claude (Claude Code or Cowork) and say, for example:
*"Use this tool to predict the top single and dual CAR-T targets for ovarian cancer."* (or type `/scart`).
Claude reads [`CLAUDE.md`](CLAUDE.md), checks your computer, installs or repairs the environment (asking first), asks for each input
and threshold in the chat (with the defaults shown), runs the modules one at a time in a **new folder per run**, and shows live
progress in a browser page with the SCART logo. You only need to download the reference files yourself (Tabula Sapiens tissue file,
HPA and Tabula Sapiens safety atlases) and tell Claude their paths.
