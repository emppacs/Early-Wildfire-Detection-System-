import math
from src.utils.local_file import LocalFile
from scripts.predict import Predictor


class ModelEnsemble:
    def __init__(self, accuracies):
        """
        accuracies: list of model accuracies between 0 and 1
        """
        self.accuracies = accuracies
    
    def __sigmoid(self, x):
        return 1 / (1 + math.exp(-x))
    
    def predict(self, predictions, confidences):
        """
        predictions: list of labels: 'fire' or 'no fire'
        confidences: list of model output confidence scores (0-1)

        Returns:
            final_pred  -> 'fire' or 'no fire'
            prob_fire   -> probability between 0 and 1
            vote_sum    -> total weighted vote before sigmoid
        """
        if not (len(predictions) == len(confidences) == len(self.accuracies)):
            raise ValueError("Mismatch: predictions, confidences, and accuracies must align")

        vote_sum = 0

        for pred, conf, acc in zip(predictions, confidences, self.accuracies):

            # Boost factor: accuracy amplifies impact
            weight = (2 * acc) * conf       # accuracy-weighted confidence

            p = pred.lower().strip()

            if p == "fire":
                vote_sum += weight
            elif p in ("no fire", "no_fire"):
                vote_sum -= weight
            else:
                raise ValueError("Prediction must be 'fire' or 'no fire'")

        # Convert weighted sum to probability
        prob_fire = self.__sigmoid(vote_sum)
        final_pred = "fire" if prob_fire >= 0.5 else "no fire"
        
        conf = prob_fire if prob_fire > 0.5 else 1-prob_fire
        return final_pred, conf


class ModelUI(ModelEnsemble):
    def __init__(self, accuracies):
        super().__init__(accuracies)

        # self.accuracies = accuracies
        # Placeholder for file dialog logic
        local = LocalFile()
        self.filepath = local.get_file()

    def to_cli(self):
        print("\n[Opening file dialog...]")
        print("")
            
        # inference on image file
        model_rf = Predictor.predict_fire(self.filepath)
        model_XGB = {'result': 'fire', 'confidence': 0.68}
        model_SVM = {'result': 'no fire', 'confidence': 0.78}

        model_result = ModelEnsemble(accuracies=self.accuracies)
            
        if type(model_rf) == dict:
            preds = [model_rf.get('result'), model_SVM.get('result'), model_XGB.get('result')]
            conf = [model_rf.get('confidence'), model_SVM.get('confidence'), model_XGB.get('confidence')]
        
            result = {
                'rf': model_rf,
                'svm': model_SVM,
                'xgb': model_XGB,
                'prediction': model_result.predict(predictions=preds, confidences=conf)
            }
            
            print(f"<< Result: {result['prediction'][0].upper()}, Confidence: {round(100*result['prediction'][1], 2)}% >>")
            