def generate_ntt_test_case(filename="input1e7.txt", n=10000000, modulus=998244353):
    """
    生成一个大规模多项式乘积样例：
    两个长度为 n 的全 1 序列。
    预期结果：1, 2, 3, ..., n-1, n, n-1, ..., 2, 1
    """
    with open(filename, "w") as f:
        # 第一行：模数
        f.write(f"{modulus}\n")
        # 第二行：两个多项式的长度
        f.write(f"{n} {n}\n")
        
        # 第三行：第一个多项式系数 (全为 1)
        f.write(" ".join(["100"] * n) + "\n")
        
        # 第四行：第二个多项式系数 (全为 1)
        f.write(" ".join(["100"] * n) + "\n")

    print(f"成功生成测试样例到 {filename}")
    print(f"规模：N={n}, 2N-1={2*n-1}")

if __name__ == "__main__":
    generate_ntt_test_case()