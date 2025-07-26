# HumanPolicy Repository

## Git Structure and Workflow

This repository is set up with a dual-remote configuration to facilitate collaboration and easy synchronization with the original project.

### Remotes
- **origin**: This is the user's personal fork or copy of the repository (e.g., `https://github.com/kevalshah14/CosmicBrain_HumanPolicy.git`). All user changes should be pushed here.
- **upstream**: This is the original repository (e.g., `https://github.com/RogerQi/human-policy`). Users can pull updates from here to keep their fork up to date.

### Git LFS (Large File Storage)
- This repository uses [Git LFS](https://git-lfs.github.com/) to manage large files such as model checkpoints, binaries, and datasets.
- Files tracked by LFS include:
  - `*.pt`, `*.ckpt`, `*.bin`, `*.pkl`, and any large data/model files (see `.gitattributes` for details).
- Before cloning or pushing large files, users should ensure Git LFS is installed:
  ```bash
  sudo apt-get install git-lfs
  git lfs install
  ```

### Recommended Workflow
1. **Clone the fork:**
   ```bash
   git clone https://github.com/kevalshah14/CosmicBrain_HumanPolicy.git
   cd CosmicBrain_HumanPolicy
   ```
2. **Add the original repository as upstream:**
   ```bash
   git remote add upstream https://github.com/RogerQi/human-policy.git
   ```
3. **Sync with upstream:**
   ```bash
   git pull upstream main
   # or for other branches
   git pull upstream <branch>
   ```
4. **Push changes to the fork:**
   ```bash
   git push origin main
   ```
5. **(Optional) Pull from both remotes using a script:**
   Create a script `git-pull-both.sh`:
   ```bash
   #!/bin/bash
   git pull origin main
   git pull upstream main
   ```
   Make it executable:
   ```bash
   chmod +x git-pull-both.sh
   ```
   Run it with:
   ```bash
   ./git-pull-both.sh
   ```

### File Tracking Recommendations
- **Track with LFS:** Large files such as models, binaries, and datasets.
- **Track with normal Git:** Code, scripts, configuration, and small text files.

The `.gitattributes` file contains the exact patterns tracked by LFS.

---

For any questions or issues, users are encouraged to open an issue or contact the repository maintainer. 