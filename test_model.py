from train import train_model
def test_model_accuracy():
    accuracy=train_model()
    assert accuracy >=0.80 ,f"model accuracy is very low {accuracy:.2f}"
