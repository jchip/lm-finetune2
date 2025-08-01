import json
import os

def create_custom_training_data():
    """Create custom training data - modify this with your own data"""
    
    # Example: Programming/Coding Assistant
    programming_data = [
        {"text": "<s>[INST] How do I create a Python list? [/INST] You can create a Python list using square brackets: my_list = [1, 2, 3, 4] or using the list() constructor: my_list = list([1, 2, 3, 4]). Lists are mutable and can store different data types.</s>"},
        {"text": "<s>[INST] What's the difference between append() and extend() in Python? [/INST] append() adds a single element to the end of a list, while extend() adds all elements from an iterable. For example: list.append(5) adds 5, but list.extend([5, 6]) adds both 5 and 6.</s>"},
        {"text": "<s>[INST] How do I handle exceptions in Python? [/INST] Use try-except blocks: try: risky_code() except SpecificError as e: handle_error(e) except Exception as e: handle_general_error(e) finally: cleanup_code(). The finally block always executes.</s>"},
        {"text": "<s>[INST] What is a Python decorator? [/INST] A decorator is a function that modifies another function's behavior. Use @decorator_name above a function definition. Example: @property def name(self): return self._name. Decorators are useful for logging, timing, authentication, etc.</s>"},
        {"text": "<s>[INST] How do I read a file in Python? [/INST] Use 'with open()' for safe file handling: with open('file.txt', 'r') as f: content = f.read(). This automatically closes the file. Use 'r' for read, 'w' for write, 'a' for append mode.</s>"},
    ]
    
    # Example: Data Science/Machine Learning
    ml_data = [
        {"text": "<s>[INST] What is overfitting in machine learning? [/INST] Overfitting occurs when a model learns the training data too well, including noise and outliers, resulting in poor performance on new data. Signs include high training accuracy but low validation accuracy. Solutions include regularization, cross-validation, and more training data.</s>"},
        {"text": "<s>[INST] What's the difference between supervised and unsupervised learning? [/INST] Supervised learning uses labeled data to train models for prediction (classification/regression), like predicting house prices. Unsupervised learning finds patterns in unlabeled data, like customer segmentation or anomaly detection.</s>"},
        {"text": "<s>[INST] How do I handle missing data in pandas? [/INST] Use dropna() to remove rows/columns with missing values, fillna() to replace with specific values, interpolate() for time series, or use sklearn's SimpleImputer for more advanced strategies like mean/median/mode imputation.</s>"},
        {"text": "<s>[INST] What is cross-validation? [/INST] Cross-validation splits data into multiple folds to train and validate models, providing better performance estimates. K-fold CV uses k subsets, training on k-1 and validating on 1, rotating through all combinations. Helps detect overfitting and select models.</s>"},
        {"text": "<s>[INST] When should I use Random Forest vs SVM? [/INST] Random Forest works well with mixed data types, handles missing values, and provides feature importance. Use for tabular data and when interpretability matters. SVM excels with high-dimensional data and when you need margin-based classification. RF is generally easier to tune.</s>"},
    ]
    
    # Example: Business/Finance
    business_data = [
        {"text": "<s>[INST] What is ROI and how do you calculate it? [/INST] ROI (Return on Investment) measures the efficiency of an investment. Formula: ROI = (Current Value - Original Investment) / Original Investment × 100%. For example, if you invest $1000 and it becomes $1200, ROI = (1200-1000)/1000 × 100% = 20%.</s>"},
        {"text": "<s>[INST] What's the difference between revenue and profit? [/INST] Revenue is the total income from sales before any expenses. Profit is what remains after subtracting all costs (revenue - expenses). Types of profit include gross profit (revenue - cost of goods sold) and net profit (after all expenses including taxes).</s>"},
        {"text": "<s>[INST] What is cash flow and why is it important? [/INST] Cash flow is the movement of money in and out of a business over time. Positive cash flow means more money coming in than going out. It's crucial because a profitable company can still fail if it runs out of cash to pay bills and expenses.</s>"},
        {"text": "<s>[INST] How do you calculate break-even point? [/INST] Break-even point is where total revenue equals total costs. Formula: Break-even = Fixed Costs / (Price per unit - Variable cost per unit). This tells you how many units you need to sell to cover all costs and start making profit.</s>"},
        {"text": "<s>[INST] What is market capitalization? [/INST] Market cap is the total value of a company's shares in the stock market. Calculate as: Share Price × Number of Outstanding Shares. Companies are classified as small-cap (<$2B), mid-cap ($2B-$10B), or large-cap (>$10B).</s>"},
    ]
    
    # You can choose which dataset to use or combine them
    datasets = {
        "programming": programming_data,
        "machine_learning": ml_data,
        "business": business_data,
        "combined": programming_data + ml_data + business_data
    }
    
    print("Available training datasets:")
    for i, (name, data) in enumerate(datasets.items(), 1):
        print(f"{i}. {name.title()} ({len(data)} samples)")
    
    choice = input("\nChoose dataset (enter number or name): ").strip().lower()
    
    # Handle user choice
    if choice.isdigit():
        choices = list(datasets.keys())
        if 1 <= int(choice) <= len(choices):
            selected_name = choices[int(choice) - 1]
        else:
            print("Invalid choice, using combined dataset")
            selected_name = "combined"
    else:
        selected_name = choice if choice in datasets else "combined"
    
    selected_data = datasets[selected_name]
    
    # Save to file
    os.makedirs("data", exist_ok=True)
    output_file = f"data/{selected_name}_training.jsonl"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in selected_data:
            f.write(json.dumps(item) + '\n')
    
    print(f"\nCustom training data created: {output_file}")
    print(f"Dataset: {selected_name.title()}")
    print(f"Samples: {len(selected_data)}")
    
    # Show sample
    print(f"\nSample entry:")
    print(f"Text: {selected_data[0]['text'][:100]}...")
    
    return output_file, selected_name, len(selected_data)

def create_your_own_data():
    """Interactive function to create your own custom training data"""
    print("\n" + "="*50)
    print("CREATE YOUR OWN TRAINING DATA")
    print("="*50)
    print("Format: Question and Answer pairs")
    print("Type 'done' when finished\n")
    
    custom_data = []
    
    while True:
        question = input("Question: ").strip()
        if question.lower() == 'done':
            break
        
        if not question:
            continue
        
        answer = input("Answer: ").strip()
        if not answer:
            continue
        
        # Format as instruction-following format
        formatted_text = f"<s>[INST] {question} [/INST] {answer}</s>"
        custom_data.append({"text": formatted_text})
        
        print(f"Added entry {len(custom_data)}")
        
        continue_input = input("Add another? (y/n): ").strip().lower()
        if continue_input in ['n', 'no']:
            break
    
    if custom_data:
        # Save to file
        os.makedirs("data", exist_ok=True)
        output_file = "data/custom_user_training.jsonl"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in custom_data:
                f.write(json.dumps(item) + '\n')
        
        print(f"\nYour custom training data saved: {output_file}")
        print(f"Total entries: {len(custom_data)}")
        return output_file, "custom_user", len(custom_data)
    else:
        print("No data created.")
        return None, None, 0

def main():
    print("CUSTOM TRAINING DATA CREATOR")
    print("="*40)
    print("1. Use pre-made datasets (Programming, ML, Business)")
    print("2. Create your own Q&A pairs")
    print("3. Both (pre-made + your own)")
    
    choice = input("\nChoose option (1/2/3): ").strip()
    
    if choice == "1":
        return create_custom_training_data()
    elif choice == "2":
        return create_your_own_data()
    elif choice == "3":
        # First create pre-made
        file1, name1, count1 = create_custom_training_data()
        print("\nNow create your own additions...")
        file2, name2, count2 = create_your_own_data()
        
        if file2:
            # Combine both files
            combined_file = "data/combined_custom_training.jsonl"
            
            with open(combined_file, 'w', encoding='utf-8') as outf:
                # Copy first file
                with open(file1, 'r', encoding='utf-8') as inf:
                    outf.write(inf.read())
                # Copy second file
                with open(file2, 'r', encoding='utf-8') as inf:
                    outf.write(inf.read())
            
            print(f"\nCombined training data saved: {combined_file}")
            print(f"Total entries: {count1 + count2}")
            return combined_file, "combined_custom", count1 + count2
        else:
            return file1, name1, count1
    else:
        print("Invalid choice, using option 1")
        return create_custom_training_data()

if __name__ == "__main__":
    main()