def generate_ntt_test_case(filename="input_l.txt", n=100, modulus= 263882790666241):

    with open(filename, "w") as f:
        # 第一行：模数
        f.write(f"{modulus}\n")
        # 第二行：两个多项式的长度
        f.write(f"{n} {(n//2)}\n")
        
        # 第三行：第一个多项式系数 (全为 1)
        f.write(" ".join(["10000000"] * n) + "\n")
        
        # 第四行：第二个多项式系数 (全为 1)
        f.write(" ".join(["10000000"] * (n//2)) + "\n")

    print(f"成功生成测试样例到 {filename}")


if __name__ == "__main__":
    generate_ntt_test_case()