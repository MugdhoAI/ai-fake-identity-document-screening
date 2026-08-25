from fastapi.testclient import TestClient
from backend.main import app
client=TestClient(app)
def test_health():
    response=client.get('/api/health')
    assert response.status_code==200 and response.json()['mode']=='DEMO'
def test_rejects_non_image():
    response=client.post('/api/analyze',files={'document':('bad.txt',b'not an image','text/plain')})
    assert response.status_code==415

def test_full_demo_analysis():
    from pathlib import Path
    source = Path("datasets/demo/demo_real_01.png")
    if not source.exists():
        return
    response = client.post('/api/analyze', files={'document': (source.name, source.read_bytes(), 'image/png')})
    assert response.status_code == 200
    result = response.json()
    assert result['mode'] == 'DEMO'
    assert result['images']['heatmap']
