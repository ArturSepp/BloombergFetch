.. meta::
   :description: Install Bloomberg blpapi and bbg-fetch on Windows and check both imports without opening a Terminal. Live data requires a signed-in Terminal and data entitlements.

.. _installation-and-connection-prerequisites:

Install Bloomberg blpapi and bbg-fetch on Windows
=================================================

Author: `Artur Sepp <https://github.com/ArturSepp>`_ / First recorded:
`2026-08-16 <https://github.com/ArturSepp/BloombergFetch/commit/0832b666ead0e2b695113beb98f3428f051ee150>`_.

Implemented in `bbg-fetch <https://github.com/ArturSepp/BloombergFetch>`_.
Software citation: `CITATION.cff <https://github.com/ArturSepp/BloombergFetch/blob/main/CITATION.cff>`_.

Use Python 3.10 or newer. You can install both packages and check the imports
with Bloomberg Professional closed. To request data, sign in to Bloomberg
Professional on the same Windows machine with the required data entitlements.

.. _what-you-need:
.. _install-bloomberg-s-python-api:
.. _install-bbg-fetch:

Install both packages and check the imports
-------------------------------------------

In a fresh Python environment, install ``blpapi`` from Bloomberg's package index
and ``bbg-fetch`` from PyPI. Run all three commands with the same interpreter.

.. code-block:: powershell

   python -m pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi
   python -m pip install bbg-fetch
   python -c "import blpapi, bbg_fetch; print(bbg_fetch.__version__)"

The last command prints the installed ``bbg-fetch`` version. If it raises
``No module named blpapi``, see :doc:`troubleshooting`. Once both imports work,
continue with the :doc:`public API check without a Terminal <first_success>`.

Check the connection
--------------------

With Bloomberg Professional open and signed in, run the packaged diagnostic
in ``bbg-fetch`` 3.3.0 or later.

.. code-block:: powershell

   python -m bbg_fetch

``diagnostic: PASS`` means that one scalar request returned a non-missing
value. The report shows versions, dimensions and schema without printing
the value. The exit code is 0 for success, 1 for a failed request and 2
for a response with no data. See :doc:`task_install_connect_diagnose` to
choose a different security or field.

Installing behind a proxy
-------------------------

If a corporate proxy blocks Bloomberg's package index, download a compatible
wheel from the same official index and install the local file, then continue
with the ``bbg-fetch`` installation and import check above.

.. code-block:: powershell

   python -m pip install C:\path\to\blpapi-wheel.whl

See Bloomberg's `API Library
<https://professional.bloomberg.com/support/api-library/>`_ for distribution
and platform guidance.

Live Desktop API boundary
-------------------------

For a live request, Bloomberg Professional must be running and logged in on
the same machine. The Desktop API normally connects to ``localhost:8194``.
Successful session startup still does not guarantee that a requested security
or field is entitled.

The library covers request/response workflows. It does not expose streaming or
intraday subscriptions, manage Bloomberg credentials, or bypass entitlements.
For connection and response failures, see :doc:`troubleshooting`.
