plugins {
    java
}

group = "dev.noblecompanion"
version = "1.0.0"

repositories {
    mavenCentral()
    maven("https://repo.papermc.io/repository/maven-public/")
}

dependencies {
    compileOnly("io.papermc.paper:paper-api:26.3.build.224-stable")
    implementation("com.microsoft.onnxruntime:onnxruntime:1.17.0")
    testImplementation("org.junit.jupiter:junit-jupiter:5.10.2")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(25))
    }
}

tasks.withType<JavaCompile>().configureEach {
    options.release.set(25)
    options.encoding = "UTF-8"
    options.compilerArgs.addAll(listOf("-Xlint:deprecation", "-Xlint:unchecked"))
}

tasks.test {
    useJUnitPlatform()
}

tasks.jar {
    archiveBaseName.set("NobleCompanion")
    archiveClassifier.set("")
    duplicatesStrategy = DuplicatesStrategy.EXCLUDE

    from({
        configurations.runtimeClasspath.get().filter { it.exists() }.map { if (it.isDirectory) it else zipTree(it) }
    }) {
        exclude("META-INF/*.SF", "META-INF/*.DSA", "META-INF/*.RSA")
        // Ship Linux, Windows and macOS x64 natives. The plugin used to be pruned to the build
        // host's platform, which produced a jar that threw UnsatisfiedLinkError the moment anyone
        // ran it on a server that was not the developer's machine. ~30 MB per platform is a fair
        // price for a jar that works wherever it is dropped.
        exclude("ai/onnxruntime/native/*/libonnxruntime.dylib.dSYM/**")
        exclude("ai/onnxruntime/native/linux-aarch64/**")
        exclude("ai/onnxruntime/native/osx-aarch64/**")
    }
}


