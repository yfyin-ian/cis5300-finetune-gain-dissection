# Requirement files: for agents writing this directory

- One file per feature, named `<feature>.md` in lowercase with hyphens. The `# title` matches the `Feature:` trailer in commits.
- Use only these headings, in this order, and delete any that would be empty: `## 现在` (what it does now), `## 规则` (decisions), `## 不能坏` (behavior the user confirmed), `## 牵连` (features this one affects), `## 代码` (`file: function`), `## 测试`, `## 未定` (open questions).
- The headings stay in Chinese because `hw` parses them; everything under them is English.
- Describe current behavior only. History lives in git.
