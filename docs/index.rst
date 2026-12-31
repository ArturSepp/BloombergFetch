.. meta::
   :description: Get Bloomberg data into pandas with the Desktop API. Use BDP for reference fields, BDH for price history, and BDS for bulk data such as index members.
   :google-site-verification: cddUZk3Gsd1MySw42Rwuq_rMzUDcMNkJWekObx-QS9Y

.. _bbg-fetch:

Bloomberg data in Python with bbg-fetch and pandas
==================================================

Author: `Artur Sepp <https://github.com/ArturSepp>`_ / First recorded:
`2026-08-16 <https://github.com/ArturSepp/BloombergFetch/commit/0832b666ead0e2b695113beb98f3428f051ee150>`_.

Implemented in `bbg-fetch <https://github.com/ArturSepp/BloombergFetch>`_.
Software citation: `CITATION.cff <https://github.com/ArturSepp/BloombergFetch/blob/main/CITATION.cff>`_.

Use the Bloomberg Desktop API from Python to retrieve data as pandas DataFrames.
BDP returns reference fields such as a stock's last price, BDH returns historical
observations, and BDS returns bulk data such as the members of an index.

:doc:`Install Bloomberg's Python API and bbg-fetch <installation>`, then try the
:doc:`BDP, BDH and BDS examples <task_request_data>`. Live requests require a
signed-in Bloomberg Terminal on the same Windows machine and permission to read
the requested securities and fields. The package supports request/response data.
Streaming and intraday subscriptions are outside its scope.

Which call
----------

.. list-table::
   :header-rows: 1
   :widths: 32 44 24

   * - You have
     - Call
     - You get
   * - One field, several securities, a date range
     - ``fetch_field_timeseries_per_tickers``
     - Dates × securities
   * - Several fields, one security, a date range
     - ``fetch_fields_timeseries_per_ticker``
     - Dates × fields
   * - Scalar fields as of now
     - ``bdp``, or ``fetch_fundamentals`` to rename rows and columns
     - Securities × fields
   * - A bulk field for members, dividends, chains or calendars
     - ``bds``
     - One row per element

Task guides
-----------

* :doc:`task_install_connect_diagnose` — install the two packages, establish the
  local Desktop API boundary, and isolate failures without exposing data.
* :doc:`task_request_data` — choose between high-level fetchers and
  ``bdp``/``bdh``/``bds``, with their exact pandas output contracts.
* :doc:`task_research_workflows` — use option, volatility, futures,
  fixed-income, and index-constituent workflows within their stated limits.

Choosing a client
-----------------

* :doc:`comparison` — a dated, source-linked comparison with direct Bloomberg
  ``blpapi``, ``xbbg``, and ``blp``; each option has use cases it serves best.

Start here
----------

* :doc:`installation` — install ``blpapi`` and ``bbg-fetch`` and understand the
  local Terminal boundary.
* :doc:`first_success` — verify the installed public API without claiming a
  Bloomberg connection.
* :doc:`api` — inspect the real top-level request, shaping, and research
  workflow exports.
* :doc:`troubleshooting` — diagnose installation, session, entitlement, field,
  and empty-response failures.

Project links
-------------

* `Source <https://github.com/ArturSepp/BloombergFetch>`_
* `Issues <https://github.com/ArturSepp/BloombergFetch/issues>`_
* `PyPI <https://pypi.org/project/bbg-fetch/>`_
* `Changelog <https://github.com/ArturSepp/BloombergFetch/blob/main/CHANGELOG.md>`_
* `License <https://github.com/ArturSepp/BloombergFetch/blob/main/LICENSE.txt>`_
* `Citation metadata <https://github.com/ArturSepp/BloombergFetch/blob/main/CITATION.cff>`_

.. toctree::
   :maxdepth: 2
   :caption: Documentation

   installation
   task_install_connect_diagnose
   task_request_data
   task_research_workflows
   comparison
   first_success
   api
   troubleshooting
