import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Membaca dataset yang disediakan
df = pd.read_csv('data_penjualan.csv')
  

print("=== EKSPLORASI DATASET ===\n")

# 1. Display first 5 rows
print("Lima baris pertama dataset:\n")
print(df.head())
print("\n")

# 2. Display dataset summary
print("Ringkasan informasi dataset:")
print(df.info())
print("\nStatistik deskriptif:")
print(df[['Harga_Satuan', 'Jumlah_Terjual']].describe())
print("\n")

print("=== ANALISIS DATA ===\n")

# 3. Create Total_Pendapatan column
df['Total_Pendapatan'] = df['Harga_Satuan'] * df['Jumlah_Terjual']
print("Kolom Total_Pendapatan berhasil dibuat")
print("Dataset lengkap dengan kolom Total_Pendapatan:")
print(df.to_string(index=False))
print("\n")

# 4. Calculate overall total revenue
total_revenue = df['Total_Pendapatan'].sum()
print(f"Total pendapatan keseluruhan: Rp {total_revenue:,.0f}")
print("\n")

# 5. Find product with highest quantity sold
max_qty_product = df.loc[df['Jumlah_Terjual'].idxmax()]
print("Produk dengan jumlah terjual tertinggi:")
print(f"Produk: {max_qty_product['Nama_Produk']}")
print(f"Kategori: {max_qty_product['Kategori']}")
print(f"Jumlah Terjual: {max_qty_product['Jumlah_Terjual']} unit")
print("\n")

# 6. Calculate total revenue per category
revenue_by_category = df.groupby('Kategori')['Total_Pendapatan'].sum().sort_values(ascending=False)
print("Total pendapatan per kategori produk:")
for category, revenue in revenue_by_category.items():
    print(f"   {category}: Rp {revenue:,.0f}")
print("\n")

# 7. Filter transactions with quantity > 20
high_qty_transactions = df[df['Jumlah_Terjual'] > 20]
print("Transaksi dengan jumlah terjual > 20:")
print(f"Jumlah transaksi: {len(high_qty_transactions)}")
if len(high_qty_transactions) > 0:
    print("Detail transaksi:\n")
    print(high_qty_transactions[['Nama_Produk', 'Kategori', 'Harga_Satuan', 'Jumlah_Terjual', 'Total_Pendapatan']].to_string())
else:
    print("   Tidak ada transaksi dengan jumlah terjual > 20")
print("\n")

print("=== MENYIMPAN HASIL ===\n")

# 8. Create DataFrame for aggregated revenue per category
category_summary = pd.DataFrame({
    'Kategori': revenue_by_category.index,
    'Total_Pendapatan': revenue_by_category.values
}).reset_index(drop=True)

print("DataFrame ringkasan kategori:")
print(category_summary)

# 9. Save to CSV without index
category_summary.to_csv('category_summary.csv', index=False)
print("\nFile 'category_summary.csv' berhasil disimpan!")

print("\n=== RINGKASAN ANALISIS ===\n")
print(f"Total transaksi: {len(df)}")
print(f"Total produk unik: {df['Nama_Produk'].nunique()}")
print(f"Total kategori: {df['Kategori'].nunique()}")
print(f"Rata-rata jumlah terjual per transaksi: {df['Jumlah_Terjual'].mean():.2f}")
print(f"Rata-rata pendapatan per transaksi: Rp {df['Total_Pendapatan'].mean():,.0f}")

print("\n=== DETAIL PER KATEGORI ===\n")
for kategori in df['Kategori'].unique():
    data_kategori = df[df['Kategori'] == kategori]
    total_rev = data_kategori['Total_Pendapatan'].sum()
    total_qty = data_kategori['Jumlah_Terjual'].sum()
    produk_count = data_kategori['Nama_Produk'].nunique()
    print(f"{kategori}: {produk_count} produk, {total_qty} unit, Rp {total_rev:,}")

#BONUS

# Visualization revenue per category
plt.figure(figsize=(10, 6))
revenue_by_category.plot(kind='bar', color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
plt.title('Total Pendapatan per Kategori', fontsize=14, fontweight='bold')
plt.xlabel('Kategori')
plt.ylabel('Total Pendapatan (Rp)')
plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


# Distribution of quantity sold
plt.figure(figsize=(10, 6))
plt.hist(df['Jumlah_Terjual'], bins=10, edgecolor='black', alpha=0.7, color='skyblue')
plt.title('Distribusi Jumlah Terjual per Transaksi')
plt.xlabel('Jumlah Terjual')
plt.ylabel('Frekuensi')
plt.axvline(x=20, color='red', linestyle='--', label='Batas > 20 unit')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


# Distribution revenue per category pie chart
plt.figure(figsize=(8, 8))
plt.pie(revenue_by_category.values, labels=revenue_by_category.index, autopct='%1.1f%%', 
        colors=['#FF6B6B', '#4ECDC4', '#45B7D1'])
plt.title('Distribusi Pendapatan per Kategori')
plt.show()