from sklearn.datasets import load_iris
iris=load_iris()

def test_dataset():
    assert iris.data is not None
    assert iris.target is not None
def test_dataset_records():
    assert len(iris.data)==150
def test_target_records():
    assert len(set(iris.data[1]))==4
def test_dataset_classes():
    assert len(set(iris.target))==3
