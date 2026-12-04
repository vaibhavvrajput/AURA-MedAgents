import unittest
from aura import Client, Retriever, normalize, run_question
class Smoke(unittest.TestCase):
    def test_pipeline(self):
        q=normalize({'question':'Example','options':{'A':'one','B':'two'},'answer_idx':'A'})
        c=Client(True); r=run_question({k:v for k,v in q.items() if k!='gold'},c,'full',Retriever([])); self.assertEqual(r['answer'],'A'); self.assertTrue(r['critic']); self.assertEqual(len(r['calls']),6)
    def test_retrieval(self):
        self.assertEqual(Retriever([{'id':'x','text':'fever malaria'}]).search('malaria')[0]['id'],'x')
if __name__=='__main__': unittest.main()
