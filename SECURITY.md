# Security

Report vulnerabilities privately through GitHub's **Report a vulnerability**
option under Security when available. Otherwise contact the maintainer privately
through their GitHub profile. Keep exploit details out of public issues.

Include the affected revision, Python and NumPy versions, impact and a minimal
synthetic reproduction. Remove credentials and personal data. Security fixes
target the latest release.

Only diagnose trusted recordings. The loader disables pickle, but compressed
arrays can still exhaust memory. Inspect archive sizes before processing.
