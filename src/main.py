import keyboard
from src.utils.ensemble import ModelUI
from scripts.data_processor import FireDetectionPreprocessor, FireDataset
from scripts.models import Model
from scripts.predict import Predictor


def test_train(test=True):

    # Run preprocessor on training dataset
    # processor = FireDetectionPreprocessor()
    # processor.run(test)
    
    # Use the created train processed data pickle to generate a model
    if not test:
    #     Model.build_and_save()
        print('Training .......')
    else:
        print('Testing ......')
    #     # open the model to use it to test the test dataset
    #     Predictor.predict()


class Interface:
    
    def test_trainer():
        while True:
            print("\t\n======= Test-Train Interface =======")
            print("\t1. Test Model")
            print("\t2. Train Model")
            print("\t3. Return to Main Menu")
            print("\t4. Exit")
            print("=====================================")

            choice = input("Enter your choice (1-4): ")

            if choice == "1":
                    test_train()
            elif choice == "2":
                test_train(test=False)
            elif choice == '3':
                print("\nReturning to main menu...")
                break
            elif choice == '4':
                print("\nExiting ....")
                exit()
            else:
                print("\nInvalid input. Try again.")

    def user():
    while True:
        print("\t\n======== User Interface ==========")
        print("\t1. Upload an image")
        print("\t2. Return to Main menu")
        print("\t3. Exit")
        print("===================================")

        choice = input("Enter your choice (1-3): ")

        if choice == "1":
            accuracies = [0.72, 0.77, 0.83] # models reported accuracies

            display = ModelUI(accuracies=accuracies)
            display.to_cli()
                
        elif choice == "2":
            print("\nReturning to main menu...")
            break
        elif choice == '3':
            print("Exiting ....")
            exit()
        else:
            print("\nInvalid input. Try again.")

    
def main_menu():
    global selected
    while True:

        print(50*"=")
        print("\t🔥 Fire Detection System 🔥")
        print(50*"=")
        print("\tSelect an option:")
        
        print(f"\t{"> 1. Detect wildfire in images" if selected == 1 else '  1. Detect wildfire in images'} ") 
        print(f"\t{"> 2. Train or update models" if selected == 2 else '  2. Train or update models'} ") 
        print(f"\t{"> 3. Exit" if selected == 3 else '  3. Exit'} ") 
        
        print(50*"=")

        choice = input("Enter your choice (1-3): ")

        if choice == "1":
            Interface.user()
        elif choice == "2":
            print("\n[Trainer interface placeholder]")
            Interface.test_trainer()
        elif choice == "3":
            print("\nExiting...")
            break
        else:
            print("\nInvalid input. Try again.")


if __name__ == "__main__":
    selected = 1
    main_menu()