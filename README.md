# nx_py

Zero-copy tensor interoperability between [Numerical Elixir (Nx)](https://github.com/elixir-nx/nx)
and Python, built on [Pythonx](https://github.com/livebook-dev/pythonx).

This repository holds the library and the verification artefacts of an undergraduate
capstone thesis (TCC) in Computer Engineering at UTFPR, Campus Curitiba.

| Path | Contents |
|------|----------|
| [`nx_py/`](nx_py/) | The library (Mix project) — see its [README](nx_py/README.md) for usage, the backend compatibility matrix, the type table and the memory-lifetime rules |
| [`livebook_files/`](livebook_files/) | Verification scripts and the demo notebook (below) |
| [`livebook_files/results/`](livebook_files/results/) | Data measured for the thesis |
| [`tcc/`](tcc/) | The thesis (PDF, in Portuguese) and the defense slides |
| [`docs/research/`](docs/research/) | Research notes (in Portuguese) |

## The thesis

*Mecanismos de interoperabilidade entre Numerical Elixir e Python*
(Interoperability mechanisms between Numerical Elixir and Python), defended and approved in December 2026.

- Thesis: [`tcc/nx_py_tcc_monografia.pdf`](tcc/nx_py_tcc_monografia.pdf)
- Defense slides: [`tcc/nx_py_tcc_apresentacao.pdf`](tcc/nx_py_tcc_apresentacao.pdf)

The work asks how an Nx tensor can cross into an embedded Python interpreter, and back,
with and without copying its contents. `nx_py` answers by implementing the
`Pythonx.Encoder` protocol for `Nx.Tensor`: a tensor is passed to `Pythonx.eval` like any
other value, Python sees it as a NumPy array, and the backend picks the path.

| Path | Elixir → Python | Python → Elixir |
|------|-----------------|-----------------|
| `Nx.BinaryBackend` | copy (Pythonx `bytes` + NumPy-owned array) | copy |
| EXLA, `:host` client | zero-copy NumPy view over the `DeviceBuffer` | zero-copy (`Nx.from_pointer/4`) |

Main results (Chapter 4 of the thesis):

- **Memory (RSS), 10 runs per path.** On the way to Python, the copy path grows process
  memory by about twice the tensor size; the zero-copy path shows no measurable growth in
  any phase.
- **Address identity (LLDB).** Elixir, Python and an external debugger read and write the
  same address: a write made by any of them is seen by the other two.
- **Real library.** The image demo below runs scikit-image filters on an Nx tensor and
  gets back a tensor with the original type and shape, with no manual conversion.

Execution time is deliberately not measured: the question is *where* copies happen, and
the thesis focus is interoperability, not performance.

## Demo

[`livebook_files/demo_imagens.livemd`](livebook_files/demo_imagens.livemd) is the notebook
shown at the defense (in Portuguese). Open it in [Livebook](https://livebook.dev) from this
checkout:

1. **Elixir using scikit-image.** A 320×480 RGB image built as a `u8` Nx tensor is sent to
   Python and processed with Sobel edge detection, Gaussian blur or a SLIC "cartoon" effect,
   then rebuilt with `NxPy.from_python/2`.
2. **The memory gain.** A 500 MB tensor is sent to Python on both paths, and the RSS growth
   of each is shown side by side.

## Verification scripts

Each script installs its own dependencies with `Mix.install` and is run from the repository root.

| Script | What it does |
|--------|--------------|
| `nx_py_integration_proof.exs` | End-to-end round trips on both transfer paths and type coverage with a real Python interpreter |
| `rss_repetitions.exs` | Memory (RSS) measurement protocol: spawns `rss_measure.exs` once per run in a fresh VM and writes `results/rss.csv` |
| `lldb_zero_copy_auto.exs` | Uses LLDB as an external observer to show that Elixir, Python and the debugger read and write the same buffer; writes `results/lldb_zero_copy.log` when given an output path |
| `nx_py_demo.livemd` | Livebook notebook demonstrating the library API |
| `demo_imagens.livemd` | Defense demo: scikit-image on Nx tensors and the memory gain (see above) |

```bash
elixir livebook_files/nx_py_integration_proof.exs
elixir livebook_files/rss_repetitions.exs
elixir livebook_files/lldb_zero_copy_auto.exs livebook_files/results/lldb_zero_copy.log
```

The library tests run from inside `nx_py/` with `mix test`.

## Acknowledgments

Advisor: **Adolfo Neto**. Co-advisor: **Paulo Valente** ([@polvalente](https://github.com/polvalente)).

## License

[MIT](nx_py/LICENSE).
