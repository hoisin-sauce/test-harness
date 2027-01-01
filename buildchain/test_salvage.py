import sys
sys.path.insert(0, r"Z:\ivy-harness\research\bench\whack-arch\tools")
import longscope_twoagent as m

t = '{"edits":[{"path":"whack26/research/cache.py","find":"abc","replace":"xyz"},{"path":"whack26/research/pipeline.py","find":"q'
print("salvage test:", m.salvage_edits(t))
