import threading
import time

def cook_pasta():
  print("Cooking pasta..")
  time.sleep(10)
  print("Pasta is ready!")
def make_sauce():
  print("Making sauce..")
  time.sleep(8)
  print("Sauce is ready!")
def main():
  start_time = time.time()
  t1 = threading.Thread(target=cook_pasta)
  t2 = threading.Thread(target=make_sauce)
  t1.start()
  t2.start()
  t1.join()
  t2.join()
  end_time = time.time()
  print(f"Total time taken: {end_time - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
