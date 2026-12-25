"""Reference implementation for unseen-ledger-tag-retag."""
from __future__ import annotations

from pathlib import Path

p = Path("ledger/transactions.py")
s = p.read_text(encoding="utf-8")
anchor = '''    def delete(self, tx_id: int) -> bool:
        return self.transactions.delete(tx_id)
'''
addition = '''    def delete(self, tx_id: int) -> bool:
        return self.transactions.delete(tx_id)

    def rename_tag(self, old: str, new: str) -> int:
        """Replace or remove one tag across every transaction."""
        old_norm = normalize_tags([old])
        if not old_norm:
            raise ValueError("old tag is required")
        old_tag = old_norm[0]
        new_norm = normalize_tags([new]) if str(new or "").strip() else ()
        new_tag = new_norm[0] if new_norm else None
        if new_tag == old_tag:
            return 0
        changed = 0
        for tx in self.transactions.list():
            if old_tag not in tx.tags:
                continue
            tags = [t for t in tx.tags if t != old_tag]
            if new_tag is not None and new_tag not in tags:
                tags.append(new_tag)
            updated = Transaction(**{**tx.__dict__, "tags": normalize_tags(tags)})
            self.transactions.update(updated)
            changed += 1
        return changed
'''
assert anchor in s
s = s.replace(anchor, addition, 1)
p.write_text(s, encoding="utf-8")

c = Path("ledger/cli.py")
s = c.read_text(encoding="utf-8")
anchor = '''    p = tx_sub.add_parser("export")
    p.add_argument("path")
    p.add_argument("--account")
    p.add_argument("--period")
    p.add_argument("--format", choices=["csv", "json"], default="csv")
'''
addition = anchor + '''    p = tx_sub.add_parser("retag")
    p.add_argument("old")
    p.add_argument("new")
'''
assert anchor in s
s = s.replace(anchor, addition, 1)
anchor = '''                fn(conn, args.path, period=args.period,
                   account_id=account.id if account else None)
                print(f"exported to {args.path}")
'''
addition = anchor + '''            elif args.action == "retag":
                count = svc.rename_tag(args.old, args.new)
                print(f"retagged {count} transactions")
'''
assert anchor in s
s = s.replace(anchor, addition, 1)
c.write_text(s, encoding="utf-8")
print("unseen-ledger-tag-retag reference applied")
