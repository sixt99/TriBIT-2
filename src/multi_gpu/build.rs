fn main() {
    println!("cargo:rustc-link-search=native=cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rerun-if-changed=cuda/libpartition.a");
    println!("cargo:rustc-link-lib=static=partition");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
