# Releasing MCPLatch

## One-time setup

1. Make the GitHub repository public. Links and pictures on the PyPI page point to it.
2. Create an account on [pypi.org](https://pypi.org/account/register/), confirm your email address and turn on two-factor authentication.
3. In PyPI, open [Publishing](https://pypi.org/manage/account/publishing/) and add a pending publisher for GitHub:

   | Field | Value |
   |---|---|
   | PyPI project name | `mcplatch` |
   | Owner | `abhishekaryan23` |
   | Repository name | `mcplatch` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

   This doesn't reserve the name. The name is yours only after the first release.
4. In the GitHub repository, open **Settings > Environments** and create `pypi`. Add yourself as a required reviewer, so nothing is published without your approval.

## Each release

1. Change `version` in `pyproject.toml` and merge it into `main`. PyPI never lets you use the same version twice.
2. On GitHub, create a release with the tag `v` plus that version, such as `v1.0.0`.
3. Approve the `pypi` step when GitHub asks.

The [release workflow](.github/workflows/release.yml) runs the tests, builds the package and publishes it. It uses PyPI's trusted publishing, so there is no token to store.
