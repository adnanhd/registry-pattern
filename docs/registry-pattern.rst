:title: registry-pattern
:section: 7
:footer: registry-pattern 0.5.1
:header: Miscellaneous Information Manual

NAME
====

registry-pattern - name-based registries and a recursive factory that builds objects from JSON-friendly envelopes

SYNOPSIS
========

::

   from registry import TypeRegistry, FunctionalRegistry, build, serialize

   python -m registry [-V] info
   python -m registry build FILE [--dry-run] [-o OUT] [-v]
   python -m registry run FILE [--entry NAME] [-v]

DESCRIPTION
===========

registry-pattern is a Python library with two parts.
A registry maps names to classes (``TypeRegistry``) or to functions (``FunctionalRegistry``), and a class registers
itself with ``@MyRegistry.register_artifact``.

The factory ``build`` takes an envelope, a mapping of ``type``, ``data`` and ``meta``, picks the registered target
by name, checks the ``data`` against the target's pydantic schema, builds nested envelopes first, resolves ``$ref``
strings against sibling and context scope, calls the target and runs the registry hooks.
``serialize`` is the inverse and writes the envelope of an instance.

It is the validation and serialization layer of the pair with observer-pattern, which ships the envelopes between
threads, processes and machines.
The core needs Python 3.8 or later, pydantic and typing-extensions, and it runs on POSIX only, for the meters read
``/proc`` and the journal reporter uses ``syslog``.

USAGE
=====

Register a class, build it from an envelope, and write the envelope back::

   from registry import TypeRegistry, build, serialize

   class Shapes(TypeRegistry[object]):
       pass

   @Shapes.register_artifact
   class Circle:
       def __init__(self, radius: float = 1.0) -> None:
           self.radius = radius

   circle = build({"type": "Circle", "data": {"radius": 2.5}})
   print(circle.radius)                              # 2.5
   print(serialize(circle, serializator="python"))
   # {'type': 'Circle', 'data': {'radius': 2.5}, 'meta': {}}

``data`` holds the constructor arguments that the instance keeps as attributes of the same name, and ``meta`` is what
the ``serialize_meta`` hook of the registry writes.
``serializator`` is ``"python"``, ``"json"`` or ``"yaml"``, the last with the ``yaml`` extra.

``build`` also takes a class with its keyword arguments, or a name::

   build(Circle, {"radius": 2.5}, validator="python")
   build("Circle", {"radius": 2.5})
   build(Circle, "radius: 2.5\n", validator="yaml")        # with the yaml extra

A class with ``from_yaml``, ``to_yaml`` and similar methods needs only one line for each, a call of ``build`` or
``serialize``.

HOOKS
=====

Registries form a tree, and a sub-registry inherits the hooks of its parents.

``post_init(cls, instance, meta)``
   Runs after the ``__init__`` of the target during a build, and raises when the instance does not match.

``serialize_meta(cls, instance, meta)``
   Runs during ``serialize`` and writes provenance into the ``meta`` of the envelope.

``pre_call`` and ``post_call``
   Optional hooks that run before and after the call of the target.

``resolve(name, repo="prefix")`` matches a name by prefix or exactly across the tree, and a name found in several
repositories raises a ``KeyError`` that asks for a narrower ``repo``.

OBSERVABILITY
=============

Meters write measurements into the ``meta`` of the envelope: ``LifetimeMeter``, ``CPUMeter``, ``MemoryMeter``,
``IOMeter``, ``NetworkMeter``, ``HeapMeter`` and ``RecursionMeter``.
Reporters ship events to a sink: ``JournalReporter``, ``HTTPDashboardReporter`` and ``OpenTelemetryReporter``.

Meters fire before reporters at every stage.
With ``logging.basicConfig(level=logging.INFO)`` every registry creation, registration and build is logged.

COMMAND
=======

**python -m registry** [**-V**] **info**
   Prints the version, and with ``info`` the system information of the environment.

**python -m registry build** *FILE* [**--dry-run**] [**-o** *OUT*] [**-v**]
   Reads a configuration file, JSON, YAML, TOML or XML, with one envelope or a mapping of names to envelopes, and
   builds what it holds.
   **--dry-run** lists what would be built without resolving anything, and **-o** writes the result to *OUT* as JSON.

**python -m registry run** *FILE* [**--entry** *NAME*] [**-v**]
   Loads the file, builds the objects and runs the entry point *NAME*, which is ``main`` unless given.

The command imports no code of yours, so ``build`` and ``run`` resolve only the types that are registered when
``registry`` is imported.
For your own types call ``registry.build`` from a script that imports them.

INSTALLATION
============

::

   pip install .                       # from a checkout of the repository
   pip install -e '.[yaml]'            # the same, editable and with an extra

The extras are ``yaml`` for the YAML validator and serializer, the configuration engine and the command, ``otel`` for
``OpenTelemetryReporter``, ``torch`` for ``registry.experimental.torch_compat``, and ``all``.
The package is not on PyPI.

EXIT STATUS
===========

The library has no exit status.
The command exits with 0 when it succeeds and 1 when it fails.

DEVELOPMENT
===========

::

   make test       # pytest on tests/, the page test included
   make docs       # write man/registry-pattern.7 and site/registry-pattern/index.html from docs/registry-pattern.rst
   make install    # man/registry-pattern.7 into PREFIX/share/man/man7, PREFIX being ~/.local unless given

docs/registry-pattern.rst is the one source of the man page and the site page; pandoc renders both with docs/man.lua and
docs/template.html.
The Sphinx project is docs/autodoc, and it does not read this page.
A test fails when a committed page differs from what ``make docs`` would write.

registry-pattern is a library, so it has no binary of its own and no completions.
The ``torch`` tests need torch and are skipped without it.

SEE ALSO
========

observer-pattern(7), factory-pattern(7)
