Dataset Formats
===============

Enerzyme accepts :code:`pickle`, :code:`npz`, :code:`hdf5`, and :code:`aselmdb` via :code:`Datahub.data_format` (or by file suffix). Internally, preprocessed training data is stored as HDF5 under :code:`processed_dataset_<hash>/`.

Pickle
------

A dataset is a :code:`list` of dicts. Each dict is one frame or structure.

Typical keys (your names may differ; map in YAML):

- :code:`coord` / :code:`coordinates` — :code:`(N, 3)` float
- :code:`atom_type` / :code:`atomic_numbers` — :code:`(N,)`
- :code:`energy` — scalar
- :code:`grad` / :code:`forces` — :code:`(N, 3)`
- :code:`chrg` / :code:`atomic_charges` — :code:`(N,)`
- :code:`dipole` — :code:`(3,)`
- :code:`total_chrg` / :code:`total_charge` — scalar int

.. danger::
    Pickle is not secure against malicious files. Do not load untrusted pickles.

.. caution::
    Pickle compatibility depends on Python/NumPy versions. Prefer HDF5 cache (:code:`preload: true`) for long-lived projects.

NPZ
---

NumPy archive format for large numeric arrays. Use when you already store frames as stacked arrays. Field mapping in Datahub is the same as for pickle; ensure shapes match Enerzyme expectations (:code:`Nframe`, :code:`Natom`, etc.).

HDF5
----

Used both as an input format and as the **preprocessed cache** written by Datahub. Cached files live in :code:`processed_dataset_<hash>/pre_transformed.hdf5` with standardized internal field names.

ASE LMDB (:code:`aselmdb`)
--------------------------

ASE database / LMDB stores (:code:`ase.db.connect`) for large QM-labeled sets. Set :code:`data_format: aselmdb` or use a path/suffix of :code:`.aselmdb`. :code:`data_path` may be a file, a directory of DB files, or a glob. Directory expansion only picks up :code:`*.aselmdb` / :code:`*.db` files (lock files and other non-DB paths are ignored); failed connections raise instead of silently shrinking the dataset.

Lazy property accessors map ASE calculator results and :code:`atoms.info` / row :code:`data` onto Enerzyme fields:

- :code:`Ra`, :code:`Za`, :code:`N` — geometry
- :code:`E`, :code:`Fa` — energy and forces (converted from ASE eV units toward Hartree / Ha·Å⁻¹ when :code:`new_energy_unit` is not :code:`eV`)
- :code:`M2` — dipole moment via :code:`atoms.get_dipole_moment()` when the calculator has ASE ``dipole`` (e·Å)
- :code:`Qa`, :code:`Sa` — charges / magnetic moments when present on the calculator
- :code:`Q`, :code:`S` — from ASE ``charge`` and positive integer ``multiplicity``
  (also called ``spin``). The model uses ``S = multiplicity - 1``.
  A singly charged doublet has ``charge=1 multiplicity=2``.
  Both multiplicity names must agree when supplied together.
  Reserve ``Q`` and ``S`` for model inputs, graph JSON and NPZ. ASE
  readers reject those names in metadata. Rebuild older ASE data
  caches that include either input before comparing electronic states.

Roles are disjoint by design: calculator results for :code:`E` / :code:`Fa` / :code:`M2` / :code:`Qa` / :code:`Sa`; row :code:`data` for :code:`charge` / :code:`spin` / :code:`index` and custom numeric fields. If a fixed calculator name is also present in row :code:`data`, Datahub **keeps the calculator accessor** (and unit conversion) and ignores the info copy.

ASE calculator / info key names (:code:`energy`, :code:`dipole`, :code:`charge`, …) stay on the :code:`Atoms` object; Datahub only exposes the standard Enerzyme names above. Training YAML must therefore use **identity** feature/target maps
(:code:`E: null`, :code:`Fa: null`, …). Pickle-style aliases (:code:`E: energy`,
:code:`Ra: coord`) are rejected.

Property discovery does **not** rely on the first row alone: :code:`enerzyme annotate`
writes an :code:`enerzyme_properties` metadata schema, and Datahub also registers any
calculator field declared in :code:`features` / :code:`targets`. First-row probing remains
a fallback for legacy databases without schema.

:code:`enerzyme annotate` writes this format by default via :code:`QMDriver.output_file` (see :doc:`/user_guide/workflows/qm_annotation`). Enerzymette's outer AL loop still merges :code:`fragments.pkl` today — keep :code:`pickle_name: fragments.pkl` for those campaigns, or train directly from :code:`.aselmdb` outside Enerzymette.

TeraChem to pickle
------------------

Use :code:`enerzyme collect-terachem` with a JSON manifest as shown in
:doc:`/getting_started/preparing_dataset`. The reader expects one XYZ
structure per coordinate file and the same label keys throughout.

* `grad` contains the energy in field 7 of line 2 and the gradient in
  columns 2 to 4 from line 3. The output is in Ha and Ha/Å.
* `energy` takes the energy from field 1 of line 2.
* `chrg` uses column 5. `dipole` uses three values in Debye on line 6,
  converted to eÅ. Check that your output format matches before training.

For Python callers, paths in the file groups are relative to the working
directory. This example reads only coordinates, energy and gradients.

.. code-block:: python

    from enerzyme.data.terachem import picklizer

    groups = [{"coord": "run001/structure.xyz", "grad": "run001/grad.xyz"}]
    picklizer(groups, output="dataset.pkl", use_chrg=False, use_dipole=False)

Merging labeled data
--------------------

Active-learning and QM pipelines often append new pickles. Merge lists in Python, then point :code:`Datahub.datasets.training.data_path` at the combined file or maintain separate dataset keys for old vs new data.
