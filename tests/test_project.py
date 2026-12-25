import importlib.util
import unittest
import numpy as np
from PIL import Image
from waste_lab.data import ART, SIZE, preprocess
from waste_lab.documents import make_document


class DataTests(unittest.TestCase):
    def test_preprocessing(self):
        result=preprocess(Image.new("RGB",(100,80),(255,0,0)))
        self.assertEqual(result.shape,(SIZE,SIZE,3))
        self.assertEqual(result.dtype,np.float32)
        self.assertTrue(np.allclose(result[0,0],[1,0,0]))

    def test_synthetic_document(self):
        a=preprocess(make_document(0,10))
        b=preprocess(make_document(0,10))
        self.assertTrue(np.array_equal(a,b))
        self.assertFalse(np.array_equal(a,preprocess(make_document(1,10))))


class ApiTests(unittest.TestCase):
    def test_endpoints(self):
        from fastapi.testclient import TestClient
        from api import app
        from io import BytesIO
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json()["status"],"ready")
            self.assertEqual(len(client.get("/classes").json()["categories"]),5)
            self.assertEqual(client.post("/predict",files={"file":("bad.txt",b"not an image")}).status_code,400)
            self.assertEqual(client.post("/predict",files={"file":("large.png",b"x"*(10*1024*1024+1))}).status_code,413)
            self.assertEqual(client.post("/predict").status_code,422)
            with (ART/"demo-samples"/"paper.png").open("rb") as image:
                response=client.post("/predict",files={"file":("paper.png",image,"image/png")})
            self.assertEqual(response.status_code,200)
            result=response.json()
            self.assertIn(result["category"],result["scores"])
            self.assertAlmostEqual(sum(result["scores"].values()),1.,places=4)
            buffer=BytesIO()
            make_document(0,12).save(buffer,format="PNG")
            response=client.post("/documents/predict",files={"file":("doc.png",buffer.getvalue(),"image/png")})
            self.assertEqual(response.status_code,200)
            self.assertEqual(len(response.json()["scores"]),3)


@unittest.skipUnless(importlib.util.find_spec("torch"),"Install requirements-attention.txt for attention tests")
class AttentionTests(unittest.TestCase):
    def test_causal_attention(self):
        import torch
        from waste_lab.attention import SelfAttention
        x=torch.randn(2,4,8,requires_grad=True)
        output,weights=SelfAttention(8)(x,causal=True)
        self.assertEqual(tuple(output.shape),(2,4,8))
        self.assertTrue(torch.allclose(weights.sum(-1),torch.ones(2,4)))
        self.assertEqual(int(weights.triu(1).count_nonzero()),0)
        output.sum().backward()
        self.assertIsNotNone(x.grad)


if __name__=="__main__":
    unittest.main()
