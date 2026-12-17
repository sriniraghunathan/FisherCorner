# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import os, sys

sys.path.insert( 0, os.path.abspath('../../') ) #this is important to point out that the codes are outisde of the docs folder.

project = 'Pipeline for Fisher forecasting'
copyright = '2026, Srini Raghunathan'
author = 'Srini Raghunathan'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',        # To generate autodocs
    'sphinx.ext.mathjax',           # autodoc with maths
    'sphinx.ext.napoleon'           # For auto-doc configuration
]

# The docs build only needs to import fisher_tools, not run it, so the scientific
# packages are mocked instead of installed.
autodoc_mock_imports = ['numpy', 'scipy', 'pandas', 'astropy', 'pylab', 'matplotlib',
                        'healpy', 'camb', 'cobaya']
autodoc_member_order = 'bysource'

napoleon_google_docstring = False   # Turn off googledoc strings
napoleon_numpy_docstring = True     # Turn on numpydoc strings
napoleon_use_ivar = True         # For maths symbology

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
#html_static_path = ['_static']